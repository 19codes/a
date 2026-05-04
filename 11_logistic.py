import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

dataset = load_iris()

X, Y = dataset.data, dataset.target

scaler = StandardScaler()
X = scaler.fit_transform(X)

x_train, x_test, y_train, y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

tf_model = tf.keras.Sequential([
    tf.keras.layers.Dense(100,activation='relu',input_shape=(4,)),
    tf.keras.layers.Dense(3,activation='softmax')
])

tf_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

tf_model.fit(x_train,y_train,epochs=50,verbose=0)

tf_loss, tf_acc = tf_model.evaluate(x_test,y_test,verbose=0)

# logistic

log_model = tf.keras.Sequential([
    tf.keras.layers.Dense(3,activation='softmax',input_shape=(4,))
])

log_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

log_model.fit(x_train,y_train,epochs=50,verbose=0)

log_loss,log_acc = log_model.evaluate(x_test,y_test,verbose=0)

# results
print(f"Neural Network accuracy:{tf_acc}")
print(f"Logistic regression accuracy:{log_acc}")