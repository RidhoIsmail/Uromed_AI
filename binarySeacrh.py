angka = [9,4,5,3,6,7,8,2,1]
n = len(angka)
key = 4
def selectionsort():
    for i in range(0,n-1):
        min_index = i
        for j in range(i+1, n):
            if angka[min_index] > angka[j]:
                min_index = j
        angka[min_index], angka[i] = angka[i], angka[min_index]
    print(angka)

def binarySearch():
    selectionsort()
    low, up, med, status = 0, n - 1, 0, False
    while low <= up:
        med = (low + up)// 2
        if angka[med] == key:
            status = True
            print(key, "Is in position at present list")
            break
        else:
            if(key > angka[med]):
                low = med + 1
            else:
                up = med -1
    if not status:
        print(key, "Tidak ditemukan")
    
binarySearch()


