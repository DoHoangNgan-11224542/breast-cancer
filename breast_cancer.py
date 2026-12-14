import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("breast-cancer.csv")

# Tách feature (X) và nhãn (y)
X = df.iloc[:, :-1]  
y = df.iloc[:, -1]   

# Kiểm tra kiểu dữ liệu của y
print("Unique values in y:", y.unique())
print("Data type of y:", y.dtype)

# Chuyển đổi nhãn từ 'B', 'M' thành 0, 1 nếu cần
if y.dtype == 'object':
    y = y.map({'B': 0, 'M': 1})
elif y.dtype in ['float64', 'float32']:  
    y = (y > 0.5).astype(int)  # Chuyển thành nhãn 0, 1 nếu là số thực

# Kiểm tra và mã hóa các cột string trong X
label_encoders = {}
for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])  
        label_encoders[col] = le  

# Chia dữ liệu
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Kiểm tra lại y_train sau khi xử lý
print("Unique values in y_train:", y_train.unique())

# Huấn luyện mô hình Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
rfe = RFE(model, n_features_to_select=10)  
rfe.fit(X_train, y_train)

# In danh sách feature quan trọng
selected_features = X_train.columns[rfe.support_]
print("Features quan trọng:", list(selected_features))
