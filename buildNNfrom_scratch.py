import numpy as np

def sigmoid(x):
    return 1/(1 + np.exp(-x))

def Re(x):
    return x * (1 - x)

def ReLu(x):
    return np.maximum(0, x)

def ReLu_derivative(x):
    return (x > 0).astype(float)

def forward(x, w1, b1, w2, b2):
    z1 = np.dot(x ,w1) + b1
    a1 = ReLu(z1)
    z2 = np.dot(a1 ,w2) + b2
    a2 = z2
    return z1, a1, z2, a2    

def backprop(x, y, z1, a1, z2, a2, w2):
    d_a2 = (a2 - y)
    d_w2 = np.dot(a1.T, d_a2)
    d_b2 = np.sum(d_a2, axis=0, keepdims=True)
    
    d_a1 = np.dot(d_a2,w2.T) * ReLu_derivative(z1)
    d_w1 = np.dot(x.T ,d_a1)
    d_b1 = np.sum(d_a1, axis=0, keepdims=True)
    
    return d_w1, d_b1, d_w2, d_b2


x = np.array([
    [i] for i in range(-5, 6)
])
y = 2*x + 1

np.random.seed(42)
w1 = np.random.randn(1,8)
b1 = np.zeros((1,8)) 
w2 = np.random.randn(8,1) 
b2 = np.zeros((1,1))

LR = 0.001
EPOCHS = 10000

for epoch in range(EPOCHS):
    z1, a1, z2, a2 = forward(x, w1, b1, w2, b2)
    loss = np.mean((y - a2) ** 2)
    
    d_w1, d_b1, d_w2, d_b2 = backprop(x, y, z1, a1, z2, a2, w2)
    
    w1 -= LR * d_w1
    b1 -= LR * d_b1
    w2 -= LR * d_w2
    b2 -= LR * d_b2
    
    if (epoch+1) % max(1, EPOCHS//10) == 0:
        print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

print("\nHasil prediksi akhir:")
print(a2.round())
print("Target:")
print(y)
