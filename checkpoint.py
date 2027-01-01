"""Export a clean local research snapshot plus a portable Git history. No network."""
from pathlib import Path
import tempfile, hashlib, subprocess, zipfile, sys
from datetime import datetime, timezone

root=Path(__file__).resolve().parent
def git(*args):
    return subprocess.check_output(['git', *args],cwd=root).decode().strip()

def save(target):
    if git('status','--porcelain'):raise RuntimeError('Commit working files before packaging.')
    if git('branch','--show-current')!='main':raise RuntimeError('This exporter packages main only.')
    commit=git('rev-parse','HEAD')
    version=git('describe','--always','--tags')
    tracked=git('ls-files','-z').rstrip('\x00').split('\x00')
    raw=[x.relative_to(root).as_posix() for x in sorted((root/'results').glob('*.npz'))]
    if not raw:raise RuntimeError('Include reproduced results/*.npz before creating a full checkpoint.')
    paths=sorted(set(tracked+raw))
    for p in paths:
        f=root/p
        if not f.is_file() or f.is_symlink() or root not in f.resolve().parents:
            raise RuntimeError('Unsafe export path: '+p)
        if f.name.startswith('.env') or f.suffix.lower() in {'.key','.pem','.p12'}:
            raise RuntimeError('Excluded file: '+p)
    start=f"""# 系综智能 · {version}

仓库提交 {commit}

直接打开 snapshot/REPORT.html 即可阅读。核心结论与待定事项见 snapshot/STATE.md 及 snapshot/DECISIONS.md。
snapshot/ 下的代码、测试及 JSON 来自该提交，另附可重建的逐样本数组。手写数字数据许可见 snapshot/NOTICE.md。
用 Git 恢复全部 main 历史时，请在解压后的本目录执行以下命令。

    git clone ensemble-dynamics.bundle ensemble-dynamics
    cd ensemble-dynamics
    git remote rename origin archive
    git fsck --full

克隆后可将 snapshot/results 中的 npz 文件复制到克隆后的 results 目录，或按 README.md 从头复现。
在 Windows 上可用 Git Bash 运行复现脚本。若要让 Claude 参与，请在独立克隆中加载 CLAUDE.md，先独立复核 ED-003。
压缩包不含任何 GitHub 登录信息，无需网络即可查看和克隆。可用 sha256sum -c SHA256SUMS 检查文件。
"""
    with tempfile.TemporaryDirectory() as tmp:
        bundle=Path(tmp)/'ensemble-dynamics.bundle'
        git('bundle','create',str(bundle),'HEAD','refs/heads/main','--tags')
        git('bundle','verify',str(bundle))
        manifest=[]
        with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            def add(name,data):
                z.writestr(name,data)
                manifest.append(hashlib.sha256(data).hexdigest()+'  '+name)
            add('START_HERE.md',start.encode())
            add(bundle.name,bundle.read_bytes())
            for p in paths:add('snapshot/'+p,(root/p).read_bytes())
            z.writestr('SHA256SUMS','\n'.join(manifest)+'\n')
        with zipfile.ZipFile(target) as z:assert z.testzip() is None
    print(version,commit,len(paths),'files',target)

if __name__=='__main__':
    save(Path(sys.argv[1]) if len(sys.argv)>1 else Path(datetime.now(timezone.utc).strftime('Ensemble_Dynamics_%Y%m%dT%H%M%SZ.zip')))
