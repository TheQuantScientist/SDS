"""Fetch the three public UCI source files used by the experiment drivers.

Existing files are preserved. Dataset terms and attribution are available at
https://archive.ics.uci.edu/dataset/186/wine+quality,
https://archive.ics.uci.edu/dataset/9/auto+mpg, and
https://archive.ics.uci.edu/dataset/291/airfoil+self+noise.
"""
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
BASE = 'https://archive.ics.uci.edu/ml/machine-learning-databases/'
FILES = {
    'winequality-red.csv': BASE + 'wine-quality/winequality-red.csv',
    'auto-mpg.data': BASE + 'auto-mpg/auto-mpg.data',
    'airfoil_self_noise.dat': BASE + '00291/airfoil_self_noise.dat',
}

def main():
    for name, url in FILES.items():
        path = ROOT / name
        if path.exists():
            print(f'Keeping existing {name}')
            continue
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if len(data) < 1000:
            raise ValueError(f'Unexpectedly short response for {name}')
        # Exclusive creation avoids overwriting an independently created file.
        with path.open('xb') as output:
            output.write(data)
        print(f'Downloaded {name}: {len(data)} bytes')

if __name__ == '__main__':
    main()
