#!/usr/bin/env python
# coding: utf-8

# ---
# ## Step 1-Understand the problem
# | Question | Answer |
# |---|---|
# | Target(what we predict)| job category |
# | Task | **Classification** – multiple categories |
# | Features(cluse) | Resume words, skills, education and experience |
# | Measure | **F1 score** (Macro Average) |
# | User | HR team / Recruiters |

# In[26]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
sns.set_style("whitegrid")


# In[27]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\UpdatedResumeDataSet.csv")
print(df.shape)
df.head()


# ---
# ## step 3- Explore the data

# In[29]:


df.info()
print("\n Missing Values:\n",df.isnull().sum())
print("\n Duplicate rows:",df.duplicated().sum())


# In[30]:


print(df["Category"].value_counts())
df["Category"].value_counts().plot(kind="bar",title="Sentence per emotion")
plt.show()


# In[31]:


category_names={i: name for i, name in enumerate(df["Category"].unique())}
df["label"]=df["Category"].astype("category").cat.codes
print(df["label"].value_counts())


# In[32]:


from sklearn.feature_extraction.text import CountVectorizer
for emotion in df["Category"].unique():
    cv=CountVectorizer(stop_words="english",max_features=8)
    cv.fit(df.loc[df["Category"]==emotion,"Resume"])
    print(f"{emotion:9s}:{','.join(cv.get_feature_names_out())}")


# In[33]:


df=df.drop_duplicates(subset="Resume")
def clean_text(Resume):
    Resume=str(Resume).lower()
    Resume=re.sub(r"http\S+"," ",Resume)
    Resume=re.sub(r"[^a-z\s]"," ",Resume)
    Resume=re.sub(r"\s+"," ",Resume).strip()
    return Resume
df["clean_text"]=df["Resume"].apply(clean_text)

df[["Resume","clean_text","Category"]].head()


# In[ ]:





# In[ ]:




