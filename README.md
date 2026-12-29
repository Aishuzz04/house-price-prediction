# House Price Prediction with Regression and Ensemble Methods
**L&T EduTech – ML Algorithms and Model Building (Project 1)**

## Project Structure
- `data/housing_data.csv` — 1,500-record residential housing dataset
- `train_model.py` — Data preprocessing, feature engineering, EDA plots, 5-model training & evaluation
- `app.py` — Flask web application serving real-time predictions
- `templates/index.html` — Interactive web UI
- `requirements.txt`, `Procfile`, `runtime.txt` — Cloud deployment configuration

## Local Setup & Execution
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## Cloud Deployment
### Option A: Heroku
```bash
heroku create lnt-house-price-app
git init && git add . && git commit -m "Initial deploy"
git push heroku main
```
### Option B: AWS Elastic Beanstalk / EC2
1. Package the project folder and upload to AWS Elastic Beanstalk (Python 3.11 platform) with `app:app` as the WSGI entry point, or run `gunicorn -w 4 -b 0.0.0.0:8000 app:app` on an EC2 instance behind Nginx.
