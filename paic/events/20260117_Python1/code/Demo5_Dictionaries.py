dictStudDetails  = {}

for iCount in range (1,5):
    val = input("Enter value : ")
    dictStudDetails[iCount] = val

print ("All elements of dictionary : ",dictStudDetails)
print("Value based on key : ", dictStudDetails.get(1))
print("Key value pairs : ", dictStudDetails.items())

for key in dictStudDetails :
    print ("key : ", key ,"Value : ", dictStudDetails.get(key))
