tupEmpty = ()

print ("Tuple is empty: ", tupEmpty)

tup_Numbers = (1,2,3,4,5,6,7,8,9,10)
print("Tuple of numbers: ", tup_Numbers)

print("Item at index 3 : ",tup_Numbers[3])

print("Extract elements of tuple : ")
for element in tup_Numbers:
    print(element)

for iIndex in range(10):
    print (tup_Numbers[iIndex] , " + 5 = ",  tup_Numbers[iIndex] + 5)

#Slicing - [start index : end index]
print("Tuple after slicing: ",tup_Numbers[3:7])