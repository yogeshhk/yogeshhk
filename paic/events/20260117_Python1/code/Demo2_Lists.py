lstNumbers = []

#Populate the list
for iCount in range(1,11):
    lstNumbers.append(iCount)

#Print the list
print("lstNumbers: ",lstNumbers)

#Access values of list using index
print("Element at index 1 : ",lstNumbers[1])

#Slicing - [start index : end index]
print("List after slicing: ",lstNumbers[3:7])

#Remove elements
lstNumbers.remove(3)
print("Item removed from the list: ",lstNumbers)



