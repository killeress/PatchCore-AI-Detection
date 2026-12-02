# 單筆推論判定解讀

在 CAPI Web 的 `/record/<id>` 或 `/v3/record/<id>`，於「AI 判定解讀」按「開始解讀」。系統會結合當筆結構化判定證據（包含 AOI 座標偏移、分數／門檻比值、灰塵／刮痕過濾、規格內明細、邊緣與側拍資訊）以及最多 2 張關鍵切片熱力組合圖，在關閉思考模式下快速給出過／漏檢初步定因、影像視覺判讀、判定依據與具體排查方向。紀錄不足或已清理熱力圖時，會自動降級為純數據解讀並指出缺項。需要查修時，可展開原始推論 Log。

## 查閱解讀呼叫紀錄

解讀完成後，操作員可在結果下方點「👍 有幫助」，也可點「👎 需要改善」、勾選原因並選填備註後送出。同一個結果畫面可修改已送出的回饋，每次解讀各計一筆。站端 Admin 可依回饋篩選呼叫紀錄，查看內容與時間並標記「已檢視」。操作員修改內容後，該筆會重新列為待檢視。中控看板會顯示各站已回饋及需要改善的筆數。

在各站設定的中央帳號中心開啟 Web 版中控看板，以具 **Admin 權限**的參數設定帳號登入，點「AI 解讀呼叫紀錄」即可查看各站次數與合計。中控代查時，各站會向中央帳號中心確認該次授權。中控與各站 Web 均需更新。

點「查看本站紀錄」後，站端也會驗證 Admin 權限，再顯示當次送出的判定資料（含送審切片摘要，不保存原始圖片 Base64）與回傳結果。站端 Admin 亦可直接開啟 `/ai-usage`，或從「AI 判定解讀 → 呼叫紀錄」查看單筆推論的歷次呼叫。

站端 Web 從更新後開始在本站 SQLite 保存快照。每次準備送出的解讀請求計一次，多模態解讀、純數據快速解讀、快取命中與連線失敗都計入。查閱時會讀取當次送出的結構化證據與站端最後回覆。中控跨站讀取統計，離線或舊版站點會標示為無法取得。

## 三台設備各自使用本機服務

每台設備套用同一份 code-only ZIP 後，`CAPI_AD` 目錄就會有同版的 CAPI Web、`start_server.sh` 和 `ai_assistant/`。首次啟用本機服務時，管理員用 root 進入該目錄，在本站已裝好 Sidecar 相依套件的 Conda 環境中執行以下指令。安裝程式會從 `CONDA_PREFIX` 取得 Python 路徑，所以三台可以使用不同的環境名稱。

```sh
chmod +x start_server.sh
bash ai_assistant/install_local_conda.sh
```

安裝程式使用目前的 Conda 環境，會啟動監聽 `127.0.0.1:8766` 的 AI 服務、設定開機自動啟動並檢查 `/healthz`。既有 MARK OCR 使用 `127.0.0.1:8765` 的 `/health` 和 `/infer`。先前已將本機 AI 設在 8765 的設備也可執行這支安裝程式，將 AI 移到 8766 並保留模型連線設定。

已安裝本機服務的設備，套用一份 code-only ZIP 就會一起更新 Web 與 `/opt/capi-ai-assistant` 的服務程式。第一台將 ZIP 放進 staging 後執行 `./promote_update.sh`。其餘已設定自動更新的設備每 5 分鐘檢查新版，管理員待本站停止檢測後，在 Web 按「套用更新並重啟」。使用舊版安裝程式的站點也可照常操作。服務檔案有變更且服務正在執行時，更新程式會重啟服務並檢查 `/healthz`，沿用現場的 Python 環境、監聽位址與模型設定。

操作人員在設備空檔照常執行：

```sh
./start_server.sh
```

啟動時看到 `AI 解讀服務 : http://127.0.0.1:8766`，表示本站 Web 已選用本機服務。在 Web 開啟一筆已知紀錄，按「開始解讀」，即可驗證模型回覆。管理員若已明確指定 `CAPI_AI_ASSISTANT_URL`，會優先使用該網址。

## 在中央帳號主機部署

指向同一個「中央帳號中心位置」的設備共用一套 AI 解讀服務。中央主機與各站共用同一份 code-only ZIP。如果中央服務與 CAPI Web 在同一台設備，套用 code-only 時會一併更新已安裝的服務。若中央服務在另一台主機，將同一份 ZIP 送到該主機，從 ZIP 取出 `ai_assistant/`。以下範例適用於使用 systemd、具有 Python 3.10 以上版本與 venv 的 Linux 主機。先將 `zip` 設為實際的 ZIP 路徑。

```sh
zip='/path/to/patchcore_ai_release_<version>_codeonly.zip'
setup=$(mktemp -d)
unzip -q "$zip" 'ai_assistant/*' checksums.txt -d "$setup"
cd "$setup"
awk '$2 ~ /^ai_assistant\// {print}' checksums.txt | sha256sum -c -
```

**更新既有的獨立中央服務。** 校驗成功後，從剛解壓的目錄執行以下指令。腳本先備份 `/opt/capi-ai-assistant` 內的服務程式，再套用同版程式，保留原有的 venv、模型連線設定與 systemd 設定。

```sh
backup="/var/backups/capi-ai-assistant-$(date +%Y%m%d_%H%M%S)"
sudo bash ai_assistant/update_installed.sh apply "$backup"
```

服務檔案有變更時，腳本會印出備份位置。若需還原，將 `backup` 設為上一步傳入的備份目錄，執行 `sudo bash "$backup/ai_assistant_runtime/update_installed.sh" rollback "$backup"`。

### 首次安裝中央服務

**1. 安裝程式與 Python 套件。** 校驗成功後，從上一步的解壓目錄執行。若中央主機只能使用廠內套件來源，請使用該來源安裝相依套件。

```sh
python3 --version
sudo install -d -m 0755 /opt/capi-ai-assistant/ai_assistant
sudo install -m 0644 ai_assistant/*.py ai_assistant/requirements.txt /opt/capi-ai-assistant/ai_assistant/
sudo python3 -m venv /opt/capi-ai-assistant/.venv
sudo /opt/capi-ai-assistant/.venv/bin/python -m pip install -r /opt/capi-ai-assistant/ai_assistant/requirements.txt
```

**2. 設定中心與模型位址。** 建立僅供管理員讀寫的環境檔，再填入下方三行，將角括號換成現場值。中心 IPv4 是這台中央主機網卡上、各設備「中央帳號中心位置」所填的位址。模型基底可由 Stage 0 已驗通的網址移除尾端 `/chat/completions` 取得。若模型需要驗證，在同一檔案加入 `CAPI_ASSISTANT_LLM_API_KEY`。各站的 SQLite 留在原設備。

```sh
sudo touch /etc/capi-ai-assistant.env
sudo chmod 0600 /etc/capi-ai-assistant.env
sudoedit /etc/capi-ai-assistant.env
```

```ini
CAPI_ASSISTANT_BIND_IP=<帳號中心的內網 IPv4>
CAPI_ASSISTANT_LLM_BASE_URL=http://<廠內模型主機>:<連接埠>/v1
CAPI_ASSISTANT_LLM_MODEL=Qwen-27B
```

**3. 登錄並啟動 systemd 服務。** 首次安裝執行以下指令，服務會立即啟動並隨中央主機開機。日後更新程式或調整環境檔後，使用 `sudo systemctl restart capi-ai-assistant` 套用。

```sh
sudo install -m 0644 ai_assistant/capi-ai-assistant.service /etc/systemd/system/capi-ai-assistant.service
sudo systemctl daemon-reload
sudo systemctl enable --now capi-ai-assistant
systemctl is-active capi-ai-assistant
```

預期最後一行為 `active`。可用 `sudo journalctl -u capi-ai-assistant -n 50 --no-pager` 查看服務日誌。中央服務用連入的來源 IP 識別設備，請將中央主機 TCP 8765 的防火牆規則限於允許的設備網段，並確認中央主機能連至廠內 Qwen。

## 讓設備使用既有的中心位置

1. 各設備套用同一份 code-only ZIP。連向中央服務的設備使用 Python 標準函式庫讀取本站資料，服務相依套件只需裝在中央主機。
2. 使用中央服務的設備，在「設定 → 帳號管理 → 中央帳號中心位置」確認中心 IP。Web 沿用已儲存的中心 IP 與 8765 埠，修改中心位置後會在下一次點擊解讀時生效。這個位置也供中央帳號與刮痕等功能共用。本機部署和明確指定的 `CAPI_AI_ASSISTANT_URL` 只會覆寫 AI 解讀的連線位置。
3. 從設備 Web 主機測試中央服務，再在該設備開啟一筆已知紀錄，按「開始解讀」。健康檢查確認設備到中心的連線，實際解讀也會驗證中心到模型的連線。

```sh
CENTER_IP='<這台設備設定的中心 IP>'
curl --noproxy '*' -sS --connect-timeout 3 --max-time 5 -w '\nHTTP %{http_code}\n' "http://$CENTER_IP:8765/healthz"
```

### 線體已設中心 IP，解讀仍回報 503

從**失敗線體的 Web 主機**執行上面的健康檢查。若該站 Web 啟動時已指定 `CAPI_AI_ASSISTANT_URL`，請測試該網址的 `/healthz`。可依結果分辨故障位置。

- **連線被拒絕或逾時**。在中心主機執行 `ss -lntp | grep -E ':(8765|8766)\b'`。若 AI 只監聽 `127.0.0.1:8766`，它只供中心本機使用。若中心內網 IP 的 8765 已有 AI 服務監聽，再核對故障線體到該位址的路由與防火牆規則。
- **回傳 404、HTML 或其他內容**。核對該 IP 與埠上正在回應的程式。AI 解讀服務的健康檢查路徑是 `/healthz`，MARK OCR 使用 `/health`。
- **回傳 HTTP 200 和 `{"status":"ok"}`**。從故障線體再解讀一筆。若仍失敗，在中心用 `journalctl -u capi-ai-assistant --since '10 minutes ago' --no-pager` 比對這次請求的時間與紀錄編號。健康檢查只驗證到解讀服務的連線，實際解讀才會使用模型。

## 一次解讀如何找到正確的紀錄

1. 瀏覽器呼叫本站 Web 的 `POST /api/record/<id>/explain`。Web 從本站正在使用的 SQLite 唯讀擷取判定、影像與切片指標（含 AOI 座標偏移、分數／門檻比值、過濾標記、邊緣與側拍資訊）、規格內複判及可辨識的 Log 事件，並自動挑出最多 2 張關鍵切片熱力組合圖縮圖壓縮為 JPEG，一併送至中心的 `POST /v1/records/<id>/explain`。整張原圖、完整 Log 與登入帳密均留在原有流程；舊紀錄若無熱力圖則自動降級為純數據定因。
2. 中央 FastAPI 服務檢查證據包與附圖格式後，在關閉思考模式下請 `Qwen-27B` 結合數據與切片組合圖輸出結構化過／漏檢初步定因。Pydantic 驗證模型回覆後，服務以本站提供的原值組裝解讀。因此兩台設備即使都有第 123 筆紀錄，各自看到的也是自己那筆的判定與數值。
3. 結果下方會顯示從按下解讀到收到結果的耗時，以及模型回報的輸入、輸出、總 token。命中快取時本次用量為零，缺少模型用量時顯示「未回報」。可用追蹤編號在 `capi-ai-assistant.service` 的日誌查詢模式（`multimodal` / `quick`）、附圖張數、站點、紀錄 ID、服務處理耗時、用量與狀態。

解讀預設固定關閉 `Qwen-27B` 思考模式，避免浪費 GPU 算力與等待時間；每筆服務上限 35 秒，按來源、紀錄 ID、證據與附圖雜湊快取，單一 worker 保存最多 128 筆，每筆 5 分鐘。單一 worker 最多同時處理 2 筆請求，額滿時回傳 HTTP 429。舊版思考串流端點（`/explain/stream`）已停用並回傳 HTTP 410。

## 黃金測試與現場驗收

在開發或驗收環境另外安裝 `pytest`。下列指令從專案根目錄執行。

```sh
python -m pytest -q ai_assistant/tests
```

黃金集取自十筆已脫敏的歷史 NG，測試使用重新編號的紀錄、原始判定、影像數與原始推論耗時。這批匯出資料沒有 tile 分數與複判明細，因此可用來驗證缺項會列為「未保存」。預設使用同機模型替身，使每次執行能重現相同引用。在站點設定好模型連線後，可用下列指令讓廠內 Qwen 解讀同一批紀錄。

```sh
CAPI_ASSISTANT_EVAL_LIVE=1 python -m pytest -q ai_assistant/tests/test_historical_golden.py --durations=10
```

現場驗收時，選用已有工程師判讀結果的完整案例，涵蓋維持 NG、規格內複判及灰塵遮罩。請工程師交錯使用原頁與 AI 解讀，分別計時到能說出原因並指出來源為止。逐筆記錄人工查因秒數、使用解讀秒數、原因是否相符、引用是否正確及 `trace_id`。比較兩組查因時間，確認能否達到 30 秒目標。pytest 顯示的秒數只量到 API 回覆，人工查因時間需由工程師實測。
