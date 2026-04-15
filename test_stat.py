import scipy.stats as stats

table = [[9, 11], 
         [2, 18]]

res = stats.fisher_exact(table)

print(f"P-value: {res.pvalue:.4f}")
if res.pvalue < 0.05:
    print("Wynik JEST istotny statystycznie!")
else:
    print("Wynik NIE JEST istotny statystycznie.")