from pathlib import Path
root = Path(r'C:\Users\neore\.cargo\registry\src\index.crates.io-1949cf8c6b5b557f\burn-tensor-0.17.1\src')
for path in root.rglob('*.rs'):
    text = path.read_text(encoding='utf-8', errors='ignore')
    for keyword in ['powf', 'sqrt', 'softmax', 'from_f32', 'from_f64', 'matmul(']:
        if keyword in text:
            for line in text.splitlines():
                if keyword in line and 'pub fn' in line:
                    print(path, line)
