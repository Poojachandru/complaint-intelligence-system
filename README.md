Absolutely, Shashank — here is a **professional, polished, recruiter-friendly README.md** for your full-stack ML project.

🧠 **Complaint Intelligence System**

A full-stack Machine Learning & Semantic Search application built with:

* **Python**
* **Scikit-Learn**
* **TF-IDF**
* **Sentence Transformers**
* **FastAPI**
* **React.js**
* **Semantic Search (embeddings + cosine similarity)**
* **Data visualization (Matplotlib, Recharts)**

This project replicates a real enterprise ML pipeline used in complaint classification, intelligent search, and customer service automation.

---

## 🚀 **Project Features**

### **1. ML Product Classification**

* Extracts complaint text
* TF-IDF vectorizer
* Logistic Regression model
* Predicts categories like: *Credit Card, Loan, Mortgage, Credit Reporting, Bank Account*

### **2. Semantic Search Engine**

* Uses **sentence embeddings** (MiniLM model)
* Finds *meaningfully similar* complaints
* Supports custom top-K results
* Works like a “mini ChatGPT search” over the complaint dataset

### **3. FastAPI Backend**

REST API with:

* `POST /predict` → ML model prediction
* `POST /search` → Embedding-based similarity search
* `GET /chart-data` → Dashboard analytics
* Full CORS support

### **4. React Frontend**

Beautiful UI with:

* Predict Page (enter complaint → get prediction)
* Semantic Search Page
* Dashboard (Bar charts using Recharts)
* Global Navigation Bar

### **5. End-to-End Pipeline**

* Data cleaning
* Visualization
* Feature engineering
* Model training
* Embedding generation
* Serving model via API
* Full React interface
* Ready for deployment (Render + Vercel)

---

# 🧱 **Tech Stack**

### **Frontend**

* React.js
* Axios
* React Router
* Recharts

### **Backend**

* FastAPI
* Pydantic
* Uvicorn
* CORSMiddleware

### **Machine Learning**

* Pandas
* Numpy
* Scikit-Learn
* TF-IDF vectorizer
* Logistic Regression classifier
* SentenceTransformer (MiniLM-L6-v2)

### **Development**

* Python 3.14
* Node.js
* Git / GitHub
* Virtual environments

---

# 📂 **Project Structure**

```
complaint-intelligence-system/
│
├── backend/
│   ├── main.py
│   ├── model/
│   │   ├── product_classifier.joblib
│   │   ├── tfidf_vectorizer.joblib
│   │   ├── embeddings.npy
│   │   └── complaints_df.joblib
│
├── frontend/
│   └── my-app/
│       ├── src/
│       ├── package.json
│       └── public/
│
├── data/
│   └── complaints.csv
│
├── charts/
│   ├── complaints_per_product.png
│   ├── complaints_per_company.png
│   └── text_length_distribution.png
│
├── step1_load_data.py
├── step2_clean_and_visualize.py
├── step3_train_model.py
├── step4_generate_embeddings.py
└── README.md
```

---

# 🧪 **API Endpoints**

### **POST /predict**

Predict complaint product category.

#### Request:

```json
{
  "text": "My credit card was blocked without reason"
}
```

#### Response:

```json
{
  "prediction": "Credit card"
}
```

---

### **POST /search**

Return top-K similar complaints.

#### Request:

```json
{
  "query": "late fee issue",
  "top_k": 3
}
```

#### Response:

```json
{
  "results": [
    {
      "complaint_id": 9,
      "product": "Bank account",
      "company": "SafeMoney",
      "complaint_text": "ATM swallowed my card..."
    },
    ...
  ]
}
```

---

### **GET /chart-data**

Returns count of complaints per product for dashboard charts.

---

# ▶️ **Running the Project Locally**

## **1. Backend Setup**

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Open API docs:
👉 [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## **2. Frontend Setup**

```bash
cd frontend/my-app
npm install
npm start
```

Frontend runs at:
👉 [http://localhost:3000](http://localhost:3000)

---

# 📊 **Dashboard Preview**

Charts include:

* Complaint count per product
* Complaint count per company
* Text length distribution

(Show your `/charts/` folder images here)

---

# 🚀 **Future Enhancements**

* Deploy FastAPI on Render
* Deploy React on Vercel
* Add JWT Authentication
* Add database (PostgreSQL)
* Add full-text search using Elasticsearch
* Add user accounts + saved searches
* Improve ML model with BERT fine-tuning

---

# 🏆 **Why This Project Is Impressive**

This project demonstrates:

✔ Full-stack ML engineering skills
✔ Real API development experience
✔ Ability to integrate ML models into production
✔ Understanding of embeddings and semantic search
✔ Experience with React UI development
✔ Knowledge of FastAPI and modern Python stack
✔ Knowledge of deployment-ready architecture

Recruiters LOVE seeing this combination.

---

# 🙋 **Author**

**Poojachandru**
Machine Learning & Full-stack Engineer
GitHub: [https://github.com/Poojachandru](https://github.com/Poojachandru)

