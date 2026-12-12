# Card fraud scoring inside the transaction

An interactive web simulation of **machine learning integrated into a mainframe**: every card swipe runs through a CICS transaction, a fraud model scores it in about 1 ms on the Telum chip, and COBOL blocks or approves the payment before it completes.

## The model

**Logistic regression** (supervised binary classifier): 7 features (amount, night-time, distance from home, high-risk merchant, card not present, swipes in the last hour, foreign), 7 weights and a bias. Score = 1 / (1 + e^-z), where z = b + sum of weight x feature. A score above the threshold (0.90) means `BLOCKCARD`. The website has a full "The model we use" section explaining it.

## What you can do

- **Watch the live pipeline:** Card swipe → CICS transaction → AI scoring (Telum) → Decision. The COBOL program highlights the line that is running.
- **Change the speed** (1/s, 4/s, 12/s) and the **block threshold** (0.90 by default).
- **Fraudsters change tactics:** fraud switches to many small, rapid online charges, and the catch rate falls (model drift).
- **Retrain on recent data:** model v2 is trained and deployed while v1 keeps scoring, so no payment is stopped.
- **Off platform:** payments are approved first, copied out, and scored by a batch job hours later.
- **Swipe a card yourself:** score your own payment and see which features pushed the score up (explainable AI).
- **Compare** on-platform and off-platform results from your session.

## What is real and what is simulated

- **Real:** the model. It is a logistic regression with 7 features, trained in the browser on 3,600 labelled payments (900 epochs of gradient descent).
- **Simulated:** the payments (synthetic Db2 history), the ~8% fraud rate, the ~1 ms Telum timing and the batch job.

On real IBM Z, the model would be trained in Python, exported to ONNX, deployed with Machine Learning for z/OS, and called from CICS, with the Telum on-chip AI accelerator doing the math.

## Project structure

```
index.html      page layout
css/style.css   styles
js/app.js       data generator, model training, simulation and UI
```

Plain HTML, CSS and JavaScript, with no build step and no dependencies.

## Run locally

Open `index.html` in a browser, or serve the folder:

```
python -m http.server 8000
```

Then open http://localhost:8000.
