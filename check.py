import sqlite3
c = sqlite3.connect('retail_bi.db')
print("SQLite Data:")
print(c.execute("SELECT * FROM sales_data WHERE date='2026-04-03'").fetchall())
c.close()

print("CSV Data:")
with open('retail_data.csv', 'r', encoding='utf-8') as f:
    for line in f.readlines():
        if '2026-04-03' in line:
            print(line.strip())
