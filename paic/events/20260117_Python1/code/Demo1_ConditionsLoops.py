
iVar = int(input("Enter a number greater than 5 : "))
#
# if iVar < 5:
#     print("The number is not valid. Please enter a number greater than 5.")
# else:
#     print("The number is valid.")

#
#
# print ("Table of ",iVar, " using while loop : ")
# iCount = 1
# while iCount<=10:
#     print(iVar, " * ", iCount, " = ",iVar*iCount)
#     iCount += 1

print ("Table of ",iVar, " using For loop : ")

for iCount in range(1,11):
    print(iVar, " * ", iCount, " = ", iVar * iCount)

