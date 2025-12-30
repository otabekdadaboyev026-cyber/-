import kagglehub
import pandas as pd
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.tree import plot_tree


# path = kagglehub.dataset_download("laotse/credit-risk-dataset")
#
# print("Path to dataset files:", path)

pd.set_option('display.max_columns',None)
df=pd.read_csv(r"C:\Users\user\PycharmProjects\pythonProject\les2\credit_risk_dataset.csv")

print(df.head())

print(df.info(),end=' ')
print(df.describe())

df=df[df['person_age']<80]
df=df[df['person_emp_length']<80]

print(df.describe())

print(df.isna().sum())
df['loan_int_rate']=df['loan_int_rate'].fillna(df['loan_int_rate'].mean())

print(df.isna().sum())
# print(df.head())

lb=LabelEncoder()
df['person_home_ownership']=lb.fit_transform(df['person_home_ownership'])
lb1=LabelEncoder()
df['loan_intent']=lb1.fit_transform(df['loan_intent'])
lb2=LabelEncoder()
df['loan_grade']=lb2.fit_transform(df['loan_grade'])
lb3=LabelEncoder()
df['cb_person_default_on_file']=lb3.fit_transform(df['cb_person_default_on_file'])

# print(df.head())

x=df.drop('loan_status',axis=1)
y=df['loan_status']

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Корреляция исходных данных")
plt.show()


st=StandardScaler()
x=st.fit_transform(x)
pc=PCA()
x=pc.fit_transform(x)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


dc=DecisionTreeClassifier(max_depth=3,class_weight='balanced',min_samples_leaf=20)
dc.fit(x_train,y_train)

y_pr=dc.predict(x_test)
con=confusion_matrix(y_test,y_pr)
print(con)



# Настройка размера графиков
plt.figure(figsize=(20, 15))

# --- 1. Красивая Матрица Ошибок (Confusion Matrix) ---
plt.subplot(2, 2, 1)
sns.heatmap(con, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Матрица ошибок (Confusion Matrix)', fontsize=14)
plt.xlabel('Предсказание модели')
plt.ylabel('Реальность')
plt.gca().set_xticklabels(['Вернет (0)', 'Дефолт (1)'])
plt.gca().set_yticklabels(['Вернет (0)', 'Дефолт (1)'])

# --- 2. Важность признаков (Feature Importance) ---
# Внимание: Так как у нас PCA, признаки называются 0, 1, 2...
plt.subplot(2, 2, 2)
importances = dc.feature_importances_
# Создаем названия для PCA компонент
feature_names = [f"PCA Component {i}" for i in range(len(importances))]
sns.barplot(x=importances, y=feature_names, palette='viridis')
plt.title('Важность признаков (после PCA)', fontsize=14)
plt.xlabel('Важность')

# --- 3. Визуализация самого Дерева Решений ---
plt.subplot(2, 2, 3)
plot_tree(dc, filled=True, feature_names=feature_names, class_names=['Paid', 'Default'], rounded=True)
plt.title('Как дерево принимает решения', fontsize=14)

# --- 4. ROC-кривая (Качество модели) ---
plt.subplot(2, 2, 4)
# Получаем вероятности предсказаний
y_prob = dc.predict_proba(x_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривая', fontsize=14)
plt.legend(loc="lower right")

plt.tight_layout()
plt.show()

# from xgboost import XGBClassifier
#
# # Инициализация
# model = XGBClassifier(
#     n_estimators=100,
#     learning_rate=0.1,
#     max_depth=5,
#     scale_pos_weight=4,
#     random_state=42
# )

# model.fit(x_train,y_train)
# y_pr1=model.predict(x_test)
# con1=confusion_matrix(y_test,y_pr1)
# print(con1)

import joblib

joblib.dump(dc,'dc.pkl')
joblib.dump(lb,'lb.pkl')
joblib.dump(lb1,'lb1.pkl')
joblib.dump(lb2,'lb2.pkl')
joblib.dump(lb3,'lb3.pkl')
joblib.dump(st, 'st.pkl')
joblib.dump(pc, 'pc.pkl')

