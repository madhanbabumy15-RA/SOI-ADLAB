from sklearn.linear_model import LogisticRegression

# Number of complaints made by each customer
x = [[0], [0], [1], [1], [2], [2], [3], [4], [4], [5], [6], [6], [7], [8], [9]]

# Label: 0 = Stay, 1 = Leave
y = [0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1]

model = LogisticRegression()

model.fit(x, y)

m = model.coef_[0][0]
c = model.intercept_[0]

print("Slope:", m)
print("Intercept:", c)

# Test new customers
new_customers = [[1], [7]]

predictions = model.predict(new_customers)
probabilities = model.predict_proba(new_customers)

for customer, pred, prob in zip(new_customers, predictions, probabilities):
    result = "Leave" if pred == 1 else "Stay"
    print(f"Complaints: {customer[0]} -> {result} (probability of leaving: {prob[1]:.2f})")