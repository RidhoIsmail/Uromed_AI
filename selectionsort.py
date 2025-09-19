angka = [3,4,5,2,1]
n = len(angka)

for i in range(0, n-1):
    max_index = i
    for j in range(i+1, n):
        if angka[max_index] < angka[j]:
            max_index = j
    angka[i], angka[max_index] = angka[max_index], angka[i]
print(angka)