#!/usr/bin/env python
# coding: utf-8

# # LetsAI Python Programming
# 
# 

# ## Functions

# In[120]:


# Basic Function definition and calling
def multiply_by_2 (lstNumbers):
    newLstNumbers = []
    for item in lstNumbers:
        newLstNumbers.append(item * 2)
    return newLstNumbers
    
print(multiply_by_2([1,2,3]))


# In[158]:


# Basic Function definition and calling
def create_list():
    nums = []
    for number in range(0,10):
        nums.append(number)
    return nums
lst_numbers = []
lst_numbers = create_list()
print ("lst_numbers= ",lst_numbers)


# In[160]:


# Passing immutable values as arguments - int, float, tuples
# Looks like call by Value, but isnt...

def change_value(x):
    print("x=",x," id=",id(x))
    x=42
    print("x=",x," id=",id(x))
    
x = 9
print("x=",x," id=",id(x))
change_value(x)


# In[162]:


# Passing mutable values as arguments - lists, dictionaries
# Looks like call by Reference, but isnt...

def change_value(lst_numbers):
    print("List lst_numbers=",lst_numbers," id=",id(lst_numbers))
    lst_numbers.append(4)
    print("List lst_numbers=",lst_numbers," id=",id(lst_numbers))

numbers = [1, 2, 3]
print("List numbers=",numbers," id=",id(numbers))
change_value(numbers)
print("List numbers=",numbers," id=",id(numbers))


# In[128]:


#Variable Number of positional arguments - *args
def add_numbers(*args):
    total = 0
    for num in args:
        total += num
    return total

print(add_numbers(1, 2, 3))
print(add_numbers(5, 10, 15, 20))


# In[130]:


#Variable Number of keyword arguments - **kwargs
def stud_details(**kwargs):
    print(kwargs)
    for key, value in kwargs.items():
        print(key, ":", value)

stud_details(name="Ramesh", percent=95)
stud_details(name="Suresh", percent=96)


# In[132]:


# Basic function to add numbers
def add(a, b):
    return a + b
print("Result = ",add(2,3))


# In[170]:


# Lambda Equivalent (Syntax -- lambda arguments: expression)

add = lambda a, b: a + b
print("Result = ",add(3, 5))
print("Type of add: ",type(add))


# In[140]:


# With Higher order functions - map(func, iterable)
lst_numbers = [1, 2, 3, 4]
lst_squares = list(map(lambda x: x**2, lst_numbers))
print(lst_squares)


# In[174]:


# Recursions Factorial of 5 : 5*4*3*2*1
# Forward phase (recursive calls)
# Backward phase (stack unwinding)

def factorial(n):
    # Base case
    if n == 1:
        return 1
    # Recursive case
    return n * factorial(n - 1)

print ("Factorial = ",factorial(5))


# ## Exception Handling

# In[180]:


# Exception handling
try:
    file = open("playersData.txt", "r")
    content = file.read()
    print(content)
except FileNotFoundError:
    print("Error: File not found")
finally:
    file.close() 


# In[186]:


# Custom exceptions

def set_temp(temp):
    if temp < 18:
        raise PermissionError("Temperature is beow 18")
try:
    set_temp(17.9)
except PermissionError as e:
    print("Alert:", e)


# ## Regular Expressions

# In[188]:


# Regular Expressions

import re

text = "Secret codes are 123, 45, 6789, 999 and 321."

# Match exactly three digits
numbers = re.findall(r'\d\d\d', text)
print(numbers)


# In[97]:


# Regular Expressions

import re

text = "Secret codes are 123, 45, 6789, 999 and 321."

# Match exactly three digits
numbers = re.findall(r'\d{3}', text)
print(numbers)


# In[192]:


# Regular Expressions
# Extract valid phone numbers in the format +91-xxxxxxxxxx from a text

import re

strText = """Please contact us at +91-9890667834 for sales inquiries.
For technical support, call +91-12345678990 during working hours.
Avoid using incorrect formats like 9890667834, +91 9876543210, or +919876543210.
Emergency contact: +91-7777709876."""

strPattern = r'\+91-\d{10}'

re.findall(strPattern, strText)


# In[206]:


# Regular Expressions
# Using groupings
import re

strText = "Contact me at user123@gmail.com OR user245@yahoo.com"

strPattern = r'(\w+)@(\w+)\.(\w+)'

print(re.findall(strPattern, strText))


# In[210]:


# Regular Expressions
# Now using search () - Search returns the first match only
import re

strText = "Contact me at user123@gmail.com OR user245@yahoo.com"

strPattern = r'(\w+)@(\w+)\.(\w+)'

objRes = re.search(strPattern, strText)

if objRes:
    print("Full match:", objRes.group())
    print("Username:", objRes.group(1))
    print("Domain name:", objRes.group(2))
    print("Extension:", objRes.group(3))


# ## File Handling

# In[190]:


# File Handling

with open("D:\\Anjali\\CourseMaterial\\PAICPython\\Day2\\playerData.txt", "w") as file:
    file.write("Ronaldo: The GOAT of Football\n")
    file.write("Sachin Tendulkar: The GOAT of Cricket\n")
    
with open("D:\\Anjali\\CourseMaterial\\PAICPython\\Day2\\playerData.txt", "r") as file:
    content = file.read()
    print(content)


# In[ ]:




