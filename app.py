import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

import student_pipeline

MARITAL = {1: "single", 2: "married", 3: "widower", 4: "divorced", 5: "facto union", 6: "legally separated"}
APPLICATION_MODE = {1: "1st phase - general contingent", 2: "Ordinance No. 612/93",
                    5: "1st phase - special contingent (Azores Island)", 7: "Holders of other higher courses",
                    10: "Ordinance No. 854-B/99", 15: "International student (bachelor)",
                    16: "1st phase - special contingent (Madeira Island)", 17: "2nd phase - general contingent",
                    18: "3rd phase - general contingent", 26: "Ordinance No. 533-A/99, item b2) (Different Plan)",
                    27: "Ordinance No. 533-A/99, item b3 (Other Institution)", 39: "Over 23 years old",
                    42: "Transfer", 43: "Change of course", 44: "Technological specialization diploma holders",
                    51: "Change of institution/course", 53: "Short cycle diploma holders",
                    57: "Change of institution/course (International)"}
COURSE = {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
          8014: "Social Service (evening attendance)", 9003: "Agronomy", 9070: "Communication Design",
          9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture", 9147: "Management",
          9238: "Social Service", 9254: "Tourism", 9500: "Nursing", 9556: "Oral Hygiene",
          9670: "Advertising and Marketing Management", 9773: "Journalism and Communication",
          9853: "Basic Education", 9991: "Management (evening attendance)"}
PREVIOUS = {1: "Secondary education", 2: "Higher education - bachelor's degree", 3: "Higher education - degree",
            4: "Higher education - master's", 5: "Higher education - doctorate", 6: "Frequency of higher education",
            9: "12th year of schooling - not completed", 10: "11th year of schooling - not completed",
            12: "Other - 11th year of schooling", 14: "10th year of schooling",
            15: "10th year of schooling - not completed",
            19: "Basic education 3rd cycle (9th/10th/11th year) or equiv.",
            38: "Basic education 2nd cycle (6th/7th/8th year) or equiv.", 39: "Technological specialization course",
            40: "Higher education - degree (1st cycle)", 42: "Professional higher technical course",
            43: "Higher education - master (2nd cycle)"}
PARENT_QUAL = {1: "Secondary Education - 12th Year of Schooling or Eq.", 2: "Higher Education - Bachelor's Degree",
               3: "Higher Education - Degree", 4: "Higher Education - Master's", 5: "Higher Education - Doctorate",
               6: "Frequency of Higher Education", 9: "12th Year of Schooling - Not Completed",
               10: "11th Year of Schooling - Not Completed", 11: "7th Year (Old)",
               12: "Other - 11th Year of Schooling", 13: "2nd year complementary high school course",
               14: "10th Year of Schooling", 18: "General commerce course",
               19: "Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv.",
               20: "Complementary High School Course", 22: "Technical-professional course",
               25: "Complementary High School Course - not concluded", 26: "7th year of schooling",
               27: "2nd cycle of the general high school course", 29: "9th Year of Schooling - Not Completed",
               30: "8th year of schooling", 31: "General Course of Administration and Commerce",
               33: "Supplementary Accounting and Administration", 34: "Unknown", 35: "Can't read or write",
               36: "Can read without having a 4th year of schooling",
               37: "Basic education 1st cycle (4th/5th year) or equiv.",
               38: "Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv.", 39: "Technological specialization course",
               40: "Higher education - degree (1st cycle)", 41: "Specialized higher studies course",
               42: "Professional higher technical course", 43: "Higher Education - Master (2nd cycle)",
               44: "Higher Education - Doctorate (3rd cycle)"}
OCCUPATION = {k: str(k) for k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 101, 102, 103, 112, 114, 121, 122, 123, 124, 125, 131, 132,
              134, 135, 141, 143, 144, 151, 152, 153, 154, 161, 163, 171, 172, 173, 174, 175, 181, 182, 183, 191, 192,
              193, 194, 195]}
MACRO = {2008: (7.6, 2.6, 0.32), 2009: (9.4, -0.8, -3.12), 2010: (10.8, 1.4, 1.74), 2011: (12.7, 3.7, -1.70),
         2012: (15.5, 2.8, -4.06), 2013: (16.2, 0.3, -0.92), 2014: (13.9, -0.3, 0.79), 2015: (12.4, 0.5, 1.79),
         2016: (11.1, 0.6, 2.02), 2017: (8.9, 1.4, 3.51)}
YES_NO = {0: "no", 1: "yes"}
EXAMPLES = {
    "Test student #44": {'Marital status': 2, 'Application mode': 39, 'Application order': 1, 'Course': 9853, 'Daytime/evening attendance': 1, 'Previous qualification': 12, 'Previous qualification (grade)': 133.1, "Mother's qualification": 37, "Father's qualification": 37, "Mother's occupation": 7, "Father's occupation": 8, 'Admission grade': 103.0, 'Displaced': 0, 'Debtor': 0, 'Tuition fees up to date': 1, 'Gender': 0, 'Scholarship holder': 0, 'Age at enrollment': 41, 'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6, 'Curricular units 1st sem (evaluations)': 0, 'Curricular units 1st sem (approved)': 0, 'Curricular units 1st sem (grade)': 0.0, 'Curricular units 1st sem (without evaluations)': 0, 'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': 6, 'Curricular units 2nd sem (evaluations)': 0, 'Curricular units 2nd sem (approved)': 0, 'Curricular units 2nd sem (grade)': 0.0, 'Curricular units 2nd sem (without evaluations)': 0, 'year': 2013},
    "Test student #512": {'Marital status': 1, 'Application mode': 17, 'Application order': 2, 'Course': 9238, 'Daytime/evening attendance': 1, 'Previous qualification': 1, 'Previous qualification (grade)': 136.0, "Mother's qualification": 1, "Father's qualification": 3, "Mother's occupation": 3, "Father's occupation": 4, 'Admission grade': 126.6, 'Displaced': 1, 'Debtor': 0, 'Tuition fees up to date': 1, 'Gender': 0, 'Scholarship holder': 0, 'Age at enrollment': 18, 'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6, 'Curricular units 1st sem (evaluations)': 6, 'Curricular units 1st sem (approved)': 6, 'Curricular units 1st sem (grade)': 16.5, 'Curricular units 1st sem (without evaluations)': 0, 'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': 6, 'Curricular units 2nd sem (evaluations)': 7, 'Curricular units 2nd sem (approved)': 6, 'Curricular units 2nd sem (grade)': 17.4286, 'Curricular units 2nd sem (without evaluations)': 0, 'year': 2016}}


@st.cache_resource
def load(path):
    return joblib.load(path)


st.set_page_config(page_title="Team 23 · Student dropout risk", layout="wide")
st.title("Student dropout risk")
st.caption("Expected quality on a new intake: forward macro-F1 ≈ 0.70 (trained on earlier cohorts, tested on later ones).")
no_financial = st.checkbox("Without financial features (Debtor, Tuition fees up to date)")
bundle = load("Team23_Week4_no_financial.joblib" if no_financial else "Team23_Week3_best_pipeline.joblib")
pipeline, classes = bundle["pipeline"], bundle["classes"]

single, batch = st.tabs(["One student", "CSV upload"])

with single:
    preset = st.selectbox("Start from", ["Custom", *EXAMPLES])
    v = EXAMPLES.get(preset, {})
    pick = lambda label, options, default, col: col.selectbox(label, list(options), index=list(options).index(v.get(label, default)),
                                                              format_func=options.get,
                                                              key=f"{label}{preset}")
    num = lambda label, default, col, **kw: col.number_input(label, value=v.get(label, default), key=f"{label}{preset}", **kw)

    a, b, c = st.columns(3)
    a.subheader("Background")
    year = a.selectbox("Year of enrolment", list(MACRO), index=list(MACRO).index(v.get("year", 2017)), key=f"year{preset}")
    row = {"Marital status": pick("Marital status", MARITAL, 1, a),
           "Application mode": pick("Application mode", APPLICATION_MODE, 1, a),
           "Application order": num("Application order", 1, a, min_value=0, max_value=9),
           "Course": pick("Course", COURSE, 9500, a),
           "Daytime/evening attendance": pick("Daytime/evening attendance", {1: "daytime", 0: "evening"}, 1, a),
           "Previous qualification": pick("Previous qualification", PREVIOUS, 1, a),
           "Previous qualification (grade)": num("Previous qualification (grade)", 130.0, a, min_value=0.0, max_value=200.0),
           "Nacionality": 1,
           "Mother's qualification": pick("Mother's qualification", PARENT_QUAL, 1, b),
           "Father's qualification": pick("Father's qualification", PARENT_QUAL, 1, b),
           "Mother's occupation": pick("Mother's occupation", OCCUPATION, 9, b),
           "Father's occupation": pick("Father's occupation", OCCUPATION, 9, b),
           "Admission grade": num("Admission grade", 127.0, b, min_value=0.0, max_value=200.0),
           "Displaced": pick("Displaced", YES_NO, 1, b),
           "Educational special needs": 0,
           "Debtor": pick("Debtor", YES_NO, 0, b),
           "Tuition fees up to date": pick("Tuition fees up to date", YES_NO, 1, b),
           "Gender": pick("Gender", {0: "female", 1: "male"}, 0, b),
           "Scholarship holder": pick("Scholarship holder", YES_NO, 0, b),
           "Age at enrollment": num("Age at enrollment", 20, b, min_value=17, max_value=70),
           "International": 0}
    c.subheader("Curricular units")
    for sem in ("1st", "2nd"):
        for kind, default in (("credited", 0), ("enrolled", 6), ("evaluations", 8), ("approved", 5), ("grade", 12.5),
                              ("without evaluations", 0)):
            name = f"Curricular units {sem} sem ({kind})"
            row[name] = num(name, float(default) if kind == "grade" else default, c, min_value=0.0 if kind == "grade" else 0,
                            max_value=20.0 if kind == "grade" else 50)
    row["Unemployment rate"], row["Inflation rate"], row["GDP"] = MACRO[year]
    X = pd.DataFrame([row])

    proba = pipeline.predict_proba(X)[0]
    st.subheader("Prediction")
    st.dataframe(pd.DataFrame([proba], columns=classes).style.format("{:.2f}"), hide_index=True)

    st.subheader("Why: SHAP contributions to P(Dropout)")
    pre = pipeline[:-1]
    Xt = pd.DataFrame(np.asarray(pre.transform(X)), columns=pre.get_feature_names_out())
    sv = shap.TreeExplainer(pipeline.named_steps["model"])(Xt)
    plt.figure()
    shap.plots.waterfall(sv[0, :, 0], max_display=12, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)

with batch:
    st.write("Upload a CSV with the 36 input columns of the UCI dataset (`;` or `,` separated). "
             "The 15% of students with the highest P(Dropout) are listed for contact.")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        df["P(Dropout)"] = pipeline.predict_proba(df.drop(columns=["Target"], errors="ignore"))[:, 0]
        top = df.sort_values("P(Dropout)", ascending=False).head(int(np.ceil(0.15 * len(df))))
        st.dataframe(top)
        st.download_button("Download top 15% list", top.to_csv(index=True).encode(), "top15_dropout_risk.csv", "text/csv")
