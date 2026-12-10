# Code-only 發行包打包 SOP

本文件供維運人員從內部 GitLab 的預設分支產生 code-only 更新 ZIP。整個流程只需要 Git、Python 與 PowerShell，不需要 Codex 或其他 AI 工具。

## 適用範圍

Code-only ZIP 包含 CAPI Web 與 `ai_assistant/` 的同版程式。AI 解讀的服務模組、相依套件清單、systemd 範本及安裝／更新腳本都隨這份 ZIP 交付。ZIP 也包含後端 Python、HTML template、啟動／更新腳本、版本資訊、manifest 與 checksum。下列內容沿用現場部署：

- `deployment/torch_hub_cache/` backbone cache
- `static/` 與 `templates/imgs/` 靜態資源（必要程式檔例外，見下方）
- 模型權重、資料庫、heatmap、正式機設定與現場資料

每個專案部署 ZIP（完整包、code-only、差異包）都會把打包機上的 `capi_mes_credentials.py` 放在 ZIP 根目錄。覆蓋安裝時，設備會改用包內的 MES Oracle 密碼。只有獲授權的維運人員和設備應能取得 ZIP 及解壓後的檔案。密碼檔、發布包和校驗碼都不提交至 Git，也不上傳到 GitHub 或 GitLab Releases。

code-only 額外包含 `static/js/inference-log.js` 與 `static/css/inference-log.css`，確保推論 Log 共用模板可在舊環境正常使用。必要靜態程式檔清單維護於打包器的 `CODEONLY_REQUIRED_STATIC_FILES`，ZIP 內也會記錄其校驗碼。

若本次版本修改了上述排除內容且不在必要程式檔清單中，應先確認需加入的檔案或其他部署方式，避免遺漏必要資源。

## 環境需求

- 可連線內部 GitLab
- Git
- Python 3.10 以上
- Windows PowerShell 5.1 或 PowerShell 7

打包器使用 Python 標準函式庫，不需要先執行 `pip install -r requirements.txt`，也不需要 Codex。

## 第一次準備

```powershell
git clone http://fsrserver.cminl.oa/ai_team/ngb_capi_ad.git
cd ngb_capi_ad
git checkout master
```

首次 clone 後，請從授權的來源將 `capi_mes_credentials.py` 放在專案根目錄。此檔受 Git 忽略，打包時不需要 `--allow-dirty`。

## 每次打包

版本格式固定為 `YYYY.MM.DD.N`；同一天第幾版由最後一碼依序增加，例如 `2026.08.31.1`、`2026.08.31.2`。

先同步內部 GitLab 的預設分支，並確認 working tree 沒有任何修改：

```powershell
git checkout master
git pull --ff-only origin master
git status --short
```

`git status --short` 應完全沒有輸出。接著執行一鍵打包：

```powershell
.\build_codeonly.ps1 -Version 2026.08.31.1
```

若 Windows 執行原則阻擋 `.ps1`，只針對本次命令使用：

```powershell
powershell -ExecutionPolicy Bypass -File .\build_codeonly.ps1 -Version 2026.08.31.1
```

成功後會產生：

```text
deployment/patchcore_ai_release_2026.08.31.1_codeonly.zip
```

腳本會拒絕：

- 不符合 `YYYY.MM.DD.N` 的版本號
- 不乾淨的 Git working tree
- 專案根目錄缺少 `capi_mes_credentials.py` 或檔案為空
- Python 版本低於 3.10
- 覆寫已存在的同版本 ZIP

## 驗收 ZIP

以下命令會確認 ZIP 根目錄內有非空的密碼檔，並顯示版本、包型態、Git commit 與 dirty 狀態。Git 資訊描述版控中的程式，密碼檔的實際內容另由 ZIP 內的校驗碼驗證。

```powershell
$zip = "deployment/patchcore_ai_release_2026.08.31.1_codeonly.zip"
python -c "import json,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); m=json.loads(z.read('release_manifest.json')); assert m['contains_local_credentials'] and z.getinfo('capi_mes_credentials.py').file_size > 0; print(m['version'], m['package_type'], m['git_commit'], m['git_dirty'])" $zip
```

預期結果中的包型態為 `codeonly`，最後一欄為 `False`。ZIP 內的 `checksums.txt` 會由 production 的 `install_patch.sh` 在安裝前逐檔驗證。

## 交付與安裝

現有自動更新服務使用 HTTP。能下載 ZIP 的人也能讀取內含的密碼，請限制更新服務的網路存取範圍。

將一份原始 code-only ZIP 放到第一台設備的 `/aidata/capi_ai/update_repo/staging/`，等該台停止檢測後執行：

```bash
cd /root/Code/CAPI_AD
./promote_update.sh
```

腳本會選取 staging 中版本號最高的 code-only ZIP，在第一台套用並通過健康檢查後發布 `latest.json`。其餘已設定自動更新的設備每 5 分鐘檢查新版，下載並驗證同一份 ZIP。看到 Web 的待更新提示後，待本站停止檢測，由管理員按「套用更新並重啟」。已有舊版 `install_patch.sh` 的設備也能直接循此流程升級。

已安裝 AI 解讀服務的主機，套用 ZIP 時會一併備份並更新 `/opt/capi-ai-assistant` 中有異動的服務檔案。如果服務正在執行，檔案更新後會重啟服務並檢查 `/healthz`，沿用既有模型設定與 Python 環境。使用遠端中央服務的設備只需更新 CAPI Web 所在目錄。若中央服務在另一台主機，請將同一份 ZIP 送到該主機，依 [AI 解讀部署說明](../ai_assistant/README.md#在中央帳號主機部署) 更新。

各站經由 Web 套用更新的操作請參考 [實驗版 pull 模式自動更新流程](./experimental_auto_update.zh-TW.md)。

## 常見失敗

- **Git working tree 不乾淨**：先確認修改內容並完成 commit，或依團隊流程 stash；不要用 `--allow-dirty` 製作正式包。
- **required CODE_FILES missing**：通常是 clone 不完整、分支錯誤或打包清單未同步；先重新 pull，仍失敗就交由開發負責人處理。
- **同版本 ZIP 已存在**：使用下一個版本號，或先將舊 ZIP 移到備份位置；不要直接覆寫已發布版本。
- **本次有 static／圖片／backbone 變更**：確認變更是否已列入必要程式檔清單；清單外的變更不會隨 code-only 發布，需另行安排部署。
