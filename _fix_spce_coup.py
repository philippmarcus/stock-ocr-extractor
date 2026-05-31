import csv

INPUT_CSV = r'e:\dev\stock-ocr-extractor\data\breakouts.csv'

with open(INPUT_CSV, newline='', encoding='utf-8') as fh:
    rows = list(csv.DictReader(fh))

# Fix SPCE and COUP (found from annotation page title bar)
ticker_fixes = {
    352: 'SPCE',   # Virgin Galactic Holdings, 2020-02-10
    380: 'COUP',   # Coupa Software Inc, 2020-06-15
}

# Also revert the false-positive "FOR" that was set by final_investigate.py
if rows[380]['Ticker'] == 'FOR':
    rows[380]['Ticker'] = ''

for idx, ticker in ticker_fixes.items():
    print(f'Row {idx}: set Ticker={ticker} (was: {rows[idx]["Ticker"]!r})')
    rows[idx]['Ticker'] = ticker

with open(INPUT_CSV, 'w', newline='', encoding='utf-8') as fh:
    writer = csv.DictWriter(fh, fieldnames=['Datum', 'Ticker'])
    writer.writeheader()
    writer.writerows(rows)

print('Saved.')
print('\nFinal still-missing:')
for i, r in enumerate(rows):
    if not r['Datum'] or not r['Ticker']:
        print(f'  row {i:>4}: {r["Datum"] or "?":12} {r["Ticker"] or "?"}')
