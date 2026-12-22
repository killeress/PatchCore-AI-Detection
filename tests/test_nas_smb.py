from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import io
import os
import subprocess

import pytest

from capi_nas_smb import SMBClient, SMBError


CONFIG = dict(server='host', share='share$', base_path='ALL/AI/CAPI',
              domain='D', username='U', password='fixture-password', private_dir='unused')


class FakeSMB:
    def __init__(self):
        self.files = {}
        self.dirs = {'ALL', 'ALL/AI', 'ALL/AI/CAPI'}
        self.calls = []
        self.fail_put = {}
        self.bad_size = False
        self.fail_ls = False
        self.partial_put = False

    def __call__(self, argv, **kwargs):
        assert argv[0] == '/usr/bin/smbclient'
        assert argv[1] == '//host/share$'
        assert 'fixture-password' not in repr((argv, kwargs))
        assert '-A' in argv and kwargs.get('shell', False) is False
        self.calls.append(argv[-1])
        cmd = argv[-1].split('; ')
        directory = ''
        for item in cmd:
            verb, _, args = item.partition(' ')
            if verb == 'cd':
                directory = args.strip('"').replace('\\', '/').strip('/')
                if directory not in self.dirs:
                    return SimpleNamespace(returncode=1, stdout='', stderr='NT_STATUS_OBJECT_NAME_NOT_FOUND')
            elif verb == 'mkdir':
                name = args.strip('"')
                self.dirs.add('/'.join(filter(None, (directory, name))))
            elif verb == 'ls':
                if self.fail_ls:
                    return SimpleNamespace(returncode=1, stdout='', stderr='NT_STATUS_ACCESS_DENIED')
                lines = []
                prefix = directory + '/' if directory else ''
                for name in sorted(self.dirs):
                    if name.startswith(prefix) and '/' not in name[len(prefix):]:
                        lines.append(f'  {name[len(prefix):]} D 0 Mon Jan  1 00:00:00 2024')
                for name, size in self.files.items():
                    if name.startswith(prefix) and '/' not in name[len(prefix):]:
                        lines.append(f'  {name[len(prefix):]} A {size} Mon Jan  1 00:00:00 2024')
                return SimpleNamespace(returncode=0, stdout='\n'.join(lines), stderr='')
            elif verb == 'put':
                local, remote = args.split('" "')
                local, remote = local.strip('"'), remote.strip('"')
                if self.partial_put:
                    self.files[directory + '/' + remote] = 2
                    return SimpleNamespace(returncode=1, stdout='', stderr='NT_STATUS_CONNECTION_DISCONNECTED')
                if remote.lower().endswith('.png') and self.fail_put.get('png'):
                    return SimpleNamespace(returncode=1, stdout='', stderr=self.fail_put['png'])
                if remote.lower().endswith('.jpg') and self.fail_put.get('jpg'):
                    return SimpleNamespace(returncode=1, stdout='', stderr=self.fail_put['jpg'])
                self.files[directory + '/' + remote] = (6 if local.endswith('.jpg') else 10) + self.bad_size
            else:
                raise AssertionError('unexpected command ' + verb)
        return SimpleNamespace(returncode=0, stdout='', stderr='')


@contextmanager
def fake_auth(self):
    yield 'fixture-auth-file'


@pytest.fixture
def fake(monkeypatch):
    fake = FakeSMB()
    monkeypatch.setattr(SMBClient, '_auth_file', fake_auth)
    monkeypatch.setattr(SMBClient, '_file_size', lambda self, path: 6 if str(path).endswith('.jpg') else 10)
    return fake


def test_connection_only_reads_base_and_uses_auth_file(fake):
    SMBClient(CONFIG, fake).test_connection()
    assert len(fake.calls) == 1
    assert fake.calls[0] == 'cd "ALL\\AI\\CAPI"; ls'


def test_unconfigured_password_never_runs_client(fake):
    with pytest.raises(SMBError, match='auth'):
        SMBClient(dict(CONFIG, password=''), fake).test_connection()
    assert not fake.calls


@pytest.mark.parametrize('bad', ['x;del *', 'x";ls', '../x', 'x\ny', 'x*'])
def test_unsafe_remote_name_fails_closed(fake, bad):
    with pytest.raises(SMBError):
        SMBClient(CONFIG, fake).upload(Path('fixture.jpg'), '20261221/M/P', bad, 0)
    assert not fake.calls


def test_upload_checks_existence_and_exact_remote_size(fake):
    result = SMBClient(CONFIG, fake).upload(Path('fixture.jpg'), '20261221/M/P', 'image.jpg', 0)
    assert (result.remote_name, result.bytes_uploaded) == ('image.jpg', 6)
    assert fake.files['ALL/AI/CAPI/20261221/M/P/image.jpg'] == 6
    assert sum('; put ' in call for call in fake.calls) == 1
    assert all(not any(x in call.lower() for x in ('rename ', 'del ', 'rmdir ')) for call in fake.calls)
    assert fake.calls[-1].endswith('; ls')


def test_existing_name_even_different_case_never_put(fake):
    fake.dirs.update({'ALL/AI/CAPI/20261221', 'ALL/AI/CAPI/20261221/M', 'ALL/AI/CAPI/20261221/M/P'})
    fake.files['ALL/AI/CAPI/20261221/M/P/IMAGE.JPG'] = 6
    with pytest.raises(SMBError, match='conflict'):
        SMBClient(CONFIG, fake).upload(Path('fixture.jpg'), '20261221/M/P', 'image.jpg', 0)
    assert not any('; put ' in call for call in fake.calls)


def test_size_mismatch_is_not_success_and_retry_uses_new_name(fake):
    fake.bad_size = True
    client = SMBClient(CONFIG, fake)
    with pytest.raises(SMBError, match='size'):
        client.upload(Path('fixture.jpg'), '20261221/M/P', 'image.jpg', 0)
    fake.bad_size = False
    assert client.upload(Path('fixture.jpg'), '20261221/M/P', 'image.jpg', 1).remote_name == 'image_retry1.jpg'


def test_auth_and_network_error_do_not_trigger_format_fallback(fake, monkeypatch):
    def forbidden_conversion(*args):
        raise AssertionError('must not convert')
    monkeypatch.setattr(SMBClient, '_convert_png', forbidden_conversion)
    for error in ('NT_STATUS_LOGON_FAILURE', 'NT_STATUS_CONNECTION_DISCONNECTED',
                  'NT_STATUS_FILE_NOT_AVAILABLE'):
        fake.fail_put['png'] = error
        with pytest.raises(SMBError):
            SMBClient(CONFIG, fake).upload(Path('fixture.png'), '20261221/M/P', 'image.png', 0)
        assert not any('.jpg"' in call for call in fake.calls)


@pytest.mark.parametrize('status', ['NT_STATUS_ACCESS_DENIED', 'NT_STATUS_FILE_BLOCKED'])
def test_png_rejection_falls_back_to_separate_jpg_and_checks_actual_size(fake, monkeypatch, status):
    @contextmanager
    def converted(self, local):
        yield Path('converted.jpg')
    monkeypatch.setattr(SMBClient, '_convert_png', converted)
    fake.fail_put['png'] = status
    result = SMBClient(CONFIG, fake).upload(Path('fixture.png'), '20261221/M/P', 'image.png', 0)
    assert (result.remote_name, result.bytes_uploaded) == ('image_png.jpg', 6)
    assert fake.files['ALL/AI/CAPI/20261221/M/P/image_png.jpg'] == 6


def test_rejected_jpg_does_not_report_success(fake, monkeypatch):
    @contextmanager
    def converted(self, local):
        yield Path('converted.jpg')
    monkeypatch.setattr(SMBClient, '_convert_png', converted)
    fake.fail_put.update(png='NT_STATUS_ACCESS_DENIED', jpg='NT_STATUS_ACCESS_DENIED')
    with pytest.raises(SMBError):
        SMBClient(CONFIG, fake).upload(Path('fixture.png'), '20261221/M/P', 'image.png', 0)


def test_runner_exception_is_bounded_and_does_not_leak_sensitive_data(fake):
    def broken(*args, **kwargs):
        raise subprocess.TimeoutExpired('fixture-password', 10, output='fixture-password')
    with pytest.raises(SMBError) as error:
        SMBClient(CONFIG, broken).test_connection()
    assert 'fixture-password' not in str(error.value)
    assert len(str(error.value)) < 200


def test_access_denied_on_directory_listing_does_not_convert(fake, monkeypatch):
    fake.fail_ls = True
    def forbidden_conversion(*args):
        raise AssertionError('must not convert when directory is inaccessible')
    monkeypatch.setattr(SMBClient, '_convert_png', forbidden_conversion)
    with pytest.raises(SMBError, match='permission'):
        SMBClient(CONFIG, fake).upload(Path('fixture.png'), '', 'image.png', 0)


def test_partial_failed_put_requires_retry_and_leaves_existing_untouched(fake):
    fake.partial_put = True
    client = SMBClient(CONFIG, fake)
    with pytest.raises(SMBError, match='network'):
        client.upload(Path('fixture.jpg'), '', 'image.jpg', 0)
    fake.partial_put = False
    with pytest.raises(SMBError, match='conflict'):
        client.upload(Path('fixture.jpg'), '', 'image.jpg', 0)
    assert client.upload(Path('fixture.jpg'), '', 'image.jpg', 1).remote_name == 'image_retry1.jpg'
    assert fake.files['ALL/AI/CAPI/image.jpg'] == 2


def test_converted_name_collision_does_not_put_jpg(fake, monkeypatch):
    @contextmanager
    def converted(self, local):
        yield Path('converted.jpg')
    monkeypatch.setattr(SMBClient, '_convert_png', converted)
    fake.fail_put['png'] = 'NT_STATUS_ACCESS_DENIED'
    fake.files['ALL/AI/CAPI/image_png.jpg'] = 8
    with pytest.raises(SMBError, match='conflict'):
        SMBClient(CONFIG, fake).upload(Path('fixture.png'), '', 'image.png', 0)
    assert fake.files['ALL/AI/CAPI/image_png.jpg'] == 8
    assert not any('; put ' in call and 'image_png.jpg' in call for call in fake.calls)


def test_status_in_zero_exit_stdout_is_not_success(fake):
    def broken(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout='NT_STATUS_LOGON_FAILURE fixture-password', stderr='')
    with pytest.raises(SMBError, match='auth') as error:
        SMBClient(CONFIG, broken).test_connection()
    assert 'fixture-password' not in str(error.value)


def test_unexpected_runner_exception_is_redacted(fake):
    def broken(*args, **kwargs):
        raise RuntimeError('fixture-password')
    with pytest.raises(SMBError) as error:
        SMBClient(CONFIG, broken).test_connection()
    assert 'fixture-password' not in str(error.value)


def test_auth_file_is_private_and_removed_after_runner_failure(monkeypatch):
    import capi_nas_smb as module
    written = []
    removed = []
    class Sink(io.StringIO):
        def close(self):
            written.append(self.getvalue())
            super().close()
    info = SimpleNamespace(st_mode=0o040700, st_uid=os.getuid() if hasattr(os, 'getuid') else 0)
    monkeypatch.setattr(Path, 'lstat', lambda self: info)
    monkeypatch.setattr(module.tempfile, 'mkstemp', lambda **kw: (123, 'private-auth'))
    monkeypatch.setattr(module.os, 'fdopen', lambda *args, **kwargs: Sink())
    monkeypatch.setattr(module.os, 'unlink', removed.append)
    def broken(argv, **kwargs):
        assert argv[argv.index('-A') + 1] == 'private-auth'
        assert 'fixture-password' not in repr(argv)
        raise subprocess.TimeoutExpired('fixture-password', 1)
    with pytest.raises(SMBError, match='network timeout') as error:
        SMBClient(CONFIG, broken).test_connection()
    assert 'fixture-password' not in str(error.value)
    assert 'password = fixture-password\n' in written[0]
    assert removed == ['private-auth']


def test_conversion_encodes_jpeg_and_removes_temporary_file(monkeypatch):
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    import capi_nas_smb as module
    original = np.full((3, 3, 3), 127, dtype=np.uint8)
    ok, png = cv2.imencode('.png', original)
    assert ok
    before = png.tobytes()
    written = []
    removed = []
    class Sink(io.BytesIO):
        def close(self):
            written.append(self.getvalue())
            super().close()
    monkeypatch.setattr(np, 'fromfile', lambda *args, **kwargs: png.copy())
    monkeypatch.setattr(module.tempfile, 'mkstemp', lambda **kw: (123, 'converted.jpg'))
    monkeypatch.setattr(module.os, 'fdopen', lambda *args, **kwargs: Sink())
    monkeypatch.setattr(module.os, 'unlink', removed.append)
    with SMBClient(CONFIG)._convert_png(Path('original.png')) as converted:
        assert str(converted) == 'converted.jpg'
    assert cv2.imdecode(np.frombuffer(written[0], dtype=np.uint8), cv2.IMREAD_COLOR).shape == (3, 3, 3)
    assert written[0].startswith(b'\xff\xd8')
    assert png.tobytes() == before
    assert removed == ['converted.jpg']


def test_listing_accepts_blank_dos_attributes_and_forces_c_locale(fake):
    seen_env = []

    def runner(argv, **kwargs):
        seen_env.append(kwargs.get('env', {}))
        return SimpleNamespace(
            returncode=0,
            stdout=(
                '  .                                   D        0  Mon Dec 21 10:00:00 2026\n'
                '  ..                                  D        0  Mon Dec 21 10:00:00 2026\n'
                '  20261221                           DA        0  Mon Dec 21 10:00:00 2026\n'
                '  no_attr_file.jpg                        12345  Mon Dec 21 10:00:00 2026\n'
            ),
            stderr='',
        )

    client = SMBClient(CONFIG, runner)
    entries = client._list(['ALL', 'AI', 'CAPI'])
    assert entries['20261221'] == ('20261221', True, 0)
    assert entries['no_attr_file.jpg'] == ('no_attr_file.jpg', False, 12345)
    assert seen_env[0].get('LC_ALL') == 'C'


def test_case_insensitive_directory_reuse_and_dir_cache_reduce_smb_calls(fake):
    fake.dirs.update({'ALL/AI/CAPI/20261221', 'ALL/AI/CAPI/20261221/capi01'})
    client = SMBClient(CONFIG, fake)
    first = client.upload(Path('a.jpg'), '20261221/CAPI01/PANEL1', 'a.jpg', 0)
    assert first.remote_name == 'a.jpg'
    assert 'ALL/AI/CAPI/20261221/capi01/PANEL1/a.jpg' in fake.files
    calls_after_first = len(fake.calls)
    second = client.upload(Path('b.jpg'), '20261221/CAPI01/PANEL1', 'b.jpg', 0)
    assert second.remote_name == 'b.jpg'
    # Second file in same cached folder only runs pre-ls, put, post-ls (3 calls, 0 dir walk calls).
    assert len(fake.calls) - calls_after_first == 3


def test_png_blocked_policy_remembered_within_batch(fake, monkeypatch):
    @contextmanager
    def converted(self, local):
        yield Path('converted.jpg')
    monkeypatch.setattr(SMBClient, '_convert_png', converted)
    fake.fail_put['png'] = 'NT_STATUS_ACCESS_DENIED'
    client = SMBClient(CONFIG, fake)
    assert client.upload(Path('a.png'), '20261221/M/P', 'a.png', 0).remote_name == 'a_png.jpg'
    before_second = len(fake.calls)
    assert client.upload(Path('b.png'), '20261221/M/P', 'b.png', 0).remote_name == 'b_png.jpg'
    second_calls = fake.calls[before_second:]
    assert not any('b.png' in call for call in second_calls)
    assert any('b_png.jpg' in call for call in second_calls)
