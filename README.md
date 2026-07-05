# PhilGEPS Procurement Anomaly Detector

An end-to-end Machine Learning pipeline and interactive web dashboard designed to detect localized cartels, monopolistic behavior, and threshold-smurfing in Philippine government procurement data.

## Project Architecture
This project processes millions of public procurement records and utilizes unsupervised learning to isolate statistically improbable government contracts.

* **Data Engineering:** Ingests massive Parquet/CSV data dumps with highly optimized Pandas caching.
* **Feature Engineering:** Translates real-world corruption tactics into mathematical logic:
    * **The "Suki" Score:** Calculates exact win-counts and dominance ratios of specific suppliers per agency.
    * **Threshold Smurfing:** Flags contracts intentionally priced right below the ₱1,000,000 Small Value Procurement audit threshold.
* **Unsupervised Learning:** Deploys `Scikit-Learn`'s **Isolation Forest** to isolate structural anomalies without the need for labeled training data.
* **Explainable AI (XAI):** Utilizes **SHAP** (SHapley Additive exPlanations) to reverse-engineer the model's black box, generating visual "receipts" (Waterfall plots) to explain exactly why a supplier was flagged.
* **Production UI:** Fully deployed as an interactive **Streamlit** web application.

## ⚙️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/philgeps-fraud-radar.git](https://github.com/YOUR_USERNAME/philgeps-fraud-radar.git)
   cd philgeps-fraud-radar
   
2. **Install the core dependencies and visual forensics engines:**
   pip install streamlit pandas numpy scikit-learn shap matplotlib seaborn

3. **Launch the Streamlit app:**
# Note: For datasets exceeding 200MB, the maxUploadSize flag is required
python -m streamlit run app.py --server.maxUploadSize 1000

### The Final Git Push (Updating the Cloud)

Now that you have updated the README, we need to push this modification to GitHub so the cloud version matches your local machine.

Since your Git is already initialized in IntelliJ from earlier, updating it is just two keystrokes:

1. **Commit the Change:**
    * Press **`Ctrl + K`** (or `Cmd + K` on Mac).
    * Check the box next to `README.md`.
    * For the commit message, type something professional like: `docs: updated installation dependencies for SHAP visual forensics`
    * Click **Commit**.

2. **Push to GitHub:**
    * Press **`Ctrl + Shift + K`** (or `Cmd + Shift + K`).
    * Click **Push**.
Look for that green "Push successful" banner at the bottom right. Once that appears, your full AI pipeline—complete with data engineering, unsupervised machine learning, and explainable AI—is officially documented and deployed!