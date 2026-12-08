"""Fetch the names corpus used by Karpathy's makemore tutorials."""
from pathlib import Path
from urllib.request import urlopen

URL = 'https://raw.githubusercontent.com/karpathy/makemore/master/names.txt'

if __name__ == '__main__':
    target = Path(__file__).with_name('names.txt')
    if target.exists():
        print('Keeping existing names.txt')
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
        rows = data.decode('utf-8').splitlines()
        if len(rows) < 1000 or not all(w.isascii() and w.isalpha() and w.islower() for w in rows):
            raise ValueError('Unexpected names corpus; no file written')
        target.write_bytes(data)
        print(f'Downloaded {len(rows)} names from {URL}')
