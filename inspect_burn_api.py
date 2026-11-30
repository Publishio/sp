from pathlib import Path
root = Path(r'C:\Users\neore\.cargo\registry\src\index.crates.io-1949cf8c6b5b557f\burn-tensor-0.17.1\src')
for path in root.rglob('*.rs'):
    text = path.read_text(encoding='utf-8', errors='ignore')
    if 'pub fn relu' in text or 'pub fn softmax' in text or 'pub fn mean_dim' in text or 'pub fn permute' in text or 'pub fn reshape' in text or 'pub fn repeat' in text:
        print(path)
        for line in text.splitlines():
            if 'pub fn relu' in line or 'pub fn softmax' in line or 'pub fn mean_dim' in line or 'pub fn permute' in line or 'pub fn reshape' in line or 'pub fn repeat' in line:
                print(line)
        print()
