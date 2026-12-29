from sklearn.linear_model import LogisticRegression

# Hours studied
x = [[1], [2], [3], [4], [5], [6], [7], [8]]
# Result: 0 = Fail, 1 = Pass
y = [0, 0, 0, 0, 1, 1, 1, 1]

model = LogisticRegression()

model.fit(x, y)

m = model.coef_[0][0]
c = model.intercept_[0]

print("Slope:", m)
print("Intercept:", c)

hours = [[6]]
prediction = model.predict(hours)
probability = model.predict_proba(hours)

print("Predicted Result:", "Pass" if prediction[0] == 1 else "Fail")
print("Probability of Passing:", probability[0][1])