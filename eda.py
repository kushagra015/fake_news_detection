import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("data_set/IFND.csv", encoding="latin1")

print(data["Label"].value_counts())

sns.countplot(x="Label", data=data)

plt.title("Fake vs Real News Distribution")

plt.show()