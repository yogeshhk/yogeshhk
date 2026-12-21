setNumbers = set()

#Add elements to a set:
for iNum in range(1,11):
    setNumbers.add(iNum)

#Print the set
print("All Elements of Set : ", setNumbers)

#Access values of set using index - Not allowed
# print(setNumbers[4])

# Add duplicate element
setNumbers.add(12)
print("Adding a new element : ",setNumbers)

#Remove an element using its value
setNumbers.remove(12)
print("Removing an element : ",setNumbers)

