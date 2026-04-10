import sqlite3

# Clean CSV
with open('retail_data.csv', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    
with open('retail_data.csv', 'w', encoding='utf-8') as f:
    for line in lines:
        if 'Dairy Milk Chocolates' not in line:
            f.write(line)

# Clean DB
conn = sqlite3.connect('retail_bi.db')
cursor = conn.cursor()
cursor.execute("DELETE FROM sales_data WHERE product_name LIKE '%Chocolates%'")
conn.commit()
conn.close()
