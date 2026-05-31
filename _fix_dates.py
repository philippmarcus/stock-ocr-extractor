import csv

INPUT_CSV = r'e:\dev\stock-ocr-extractor\data\breakouts.csv'

with open(INPUT_CSV, newline='', encoding='utf-8') as fh:
    rows = list(csv.DictReader(fh))

fixes = {
    65:  '2017-09-29',   # MTCH
    75:  '2017-11-01',   # RFP
    90:  '2017-11-28',   # ASRT
    94:  '2017-11-29',   # CRC
    99:  '2017-12-13',   # RFP
    111: '2017-12-22',   # CRC
}
for idx, date in fixes.items():
    ticker = rows[idx]['Ticker']
    print(f'Row {idx:>4}: {ticker:6} -> {date}')
    rows[idx]['Datum'] = date

with open(INPUT_CSV, 'w', newline='', encoding='utf-8') as fh:
    writer = csv.DictWriter(fh, fieldnames=['Datum', 'Ticker'])
    writer.writeheader()
    writer.writerows(rows)
print('Saved.')
