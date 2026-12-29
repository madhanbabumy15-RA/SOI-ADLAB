from sklearn.linear_model import LogisticRegression

# Transaction amount in thousands of rupees
x = [[1], [3], [5], [8], [10], [15], [20], [30], [40], [50], [60], [70], [80], [90], [100]]

# Label: 0 = Genuine, 1 = Fraud
y = [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1]

model = LogisticRegression()

model.fit(x, y)

m = model.coef_[0][0]
c = model.intercept_[0]

print("Slope:", m)
print("Intercept:", c)

# Test new transactions
new_transactions = [[4], [85]]

predictions = model.predict(new_transactions)
probabilities = model.predict_proba(new_transactions)

for transaction, pred, prob in zip(new_transactions, predictions, probabilities):
    result = "Fraud" if pred == 1 else "Genuine"
    print(f"Amount: Rs. {transaction[0]},000 -> {result} (fraud probability: {prob[1]:.2f})")