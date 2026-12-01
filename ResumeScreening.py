#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\UpdatedResumeDataSet.csv")
df


# In[4]:


df.shape


# In[5]:


df.head()


# In[6]:


df.info()


# In[7]:


df.describe()


# In[8]:


df.isnull().sum()


# In[11]:


print(df['Category'].value_counts())


# In[15]:


plt.figure(figsize=(12,6))
sns.countplot(data=df,
              y="Category",order=df['Category'].value_counts().index)
plt.title("Resume category Distribution")
plt.xlabel("count")
plt.ylabel("job category")
plt.show()


# In[20]:


sns.histplot(df["Category"])


# In[29]:


plt.figure(figsize=(6,4))
sns.boxplot(x=df['Category'].value_counts())
plt.title("Resume category ")
plt.show()


# 
