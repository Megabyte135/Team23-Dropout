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
COLUMNS = (["Marital status", "Application mode", "Application order", "Course", "Daytime/evening attendance",
            "Previous qualification", "Previous qualification (grade)", "Nacionality", "Mother's qualification",
            "Father's qualification", "Mother's occupation", "Father's occupation", "Admission grade", "Displaced",
            "Educational special needs", "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
            "Age at enrollment", "International"]
           + [f"Curricular units {s} sem ({k})" for s in ("1st", "2nd")
              for k in ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")]
           + ["Unemployment rate", "Inflation rate", "GDP"])
CU_LABELS = {"enrolled": "Units enrolled", "approved": "Units passed", "grade": "Average grade (0-20)",
             "evaluations": "Exams taken", "credited": "Units credited from before", "without evaluations": "Units with no exam"}
FEATURE_LABELS = {"pass_rate_sem1": "Pass rate, 1st sem", "pass_rate_sem2": "Pass rate, 2nd sem",
                  "grade_delta": "Grade change, 2nd vs 1st sem", "pass_rate_delta": "Pass rate change, 2nd vs 1st sem",
                  "log_age": "Age at enrollment", "credited_total": "Units credited, total",
                  "enrolled_mean": "Units enrolled per sem", "no_units": "No units in a semester"}
EXAMPLES = {
    "Test student #44": {'Marital status': 2, 'Application mode': 39, 'Application order': 1, 'Course': 9853, 'Daytime/evening attendance': 1, 'Previous qualification': 12, 'Previous qualification (grade)': 133.1, "Mother's qualification": 37, "Father's qualification": 37, "Mother's occupation": 7, "Father's occupation": 8, 'Admission grade': 103.0, 'Displaced': 0, 'Debtor': 0, 'Tuition fees up to date': 1, 'Gender': 0, 'Scholarship holder': 0, 'Age at enrollment': 41, 'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6, 'Curricular units 1st sem (evaluations)': 0, 'Curricular units 1st sem (approved)': 0, 'Curricular units 1st sem (grade)': 0.0, 'Curricular units 1st sem (without evaluations)': 0, 'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': 6, 'Curricular units 2nd sem (evaluations)': 0, 'Curricular units 2nd sem (approved)': 0, 'Curricular units 2nd sem (grade)': 0.0, 'Curricular units 2nd sem (without evaluations)': 0, 'year': 2013},
    "Test student #512": {'Marital status': 1, 'Application mode': 17, 'Application order': 2, 'Course': 9238, 'Daytime/evening attendance': 1, 'Previous qualification': 1, 'Previous qualification (grade)': 136.0, "Mother's qualification": 1, "Father's qualification": 3, "Mother's occupation": 3, "Father's occupation": 4, 'Admission grade': 126.6, 'Displaced': 1, 'Debtor': 0, 'Tuition fees up to date': 1, 'Gender': 0, 'Scholarship holder': 0, 'Age at enrollment': 18, 'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6, 'Curricular units 1st sem (evaluations)': 6, 'Curricular units 1st sem (approved)': 6, 'Curricular units 1st sem (grade)': 16.5, 'Curricular units 1st sem (without evaluations)': 0, 'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': 6, 'Curricular units 2nd sem (evaluations)': 7, 'Curricular units 2nd sem (approved)': 6, 'Curricular units 2nd sem (grade)': 17.4286, 'Curricular units 2nd sem (without evaluations)': 0, 'year': 2016}}


@st.cache_resource
def load(path):
    return joblib.load(path)


st.set_page_config(page_title="Team 23 · Student dropout risk", layout="wide")
st.title("Student dropout risk")
st.write("Fill in what you know about a student: the forecast on the right updates immediately. "
         "Expected quality on a new intake: macro-F1 ≈ 0.70.")
no_financial = st.toggle("Ignore financial data (debts, tuition fees)",
                         help="Use the model trained without Debtor and Tuition fees up to date.")
bundle = load("Team23_Week4_no_financial.joblib" if no_financial else "Team23_Week3_best_pipeline.joblib")
pipeline, classes = bundle["pipeline"], bundle["classes"]

single, batch = st.tabs(["One student", "Many students (CSV)"])

with single:
    form, result = st.columns([3, 2], gap="large")
    preset = form.selectbox("Fill the form with", ["My own data", *EXAMPLES])
    v = EXAMPLES.get(preset, {})
    pick = lambda name, options, default, col, label=None: col.selectbox(label or name, list(options), format_func=options.get,
                                                                         index=list(options).index(v.get(name, default)),
                                                                         key=f"{name}{preset}")
    num = lambda name, default, col, label=None, **kw: col.number_input(label or name, value=v.get(name, default),
                                                                        key=f"{name}{preset}", **kw)

    s = form.expander("Student and admission", expanded=True)
    a, b = s.columns(2)
    year = a.selectbox("Year of enrollment", list(MACRO), index=list(MACRO).index(v.get("year", 2017)), key=f"year{preset}",
                       help="Sets unemployment, inflation and GDP of that year.")
    row = {"Course": pick("Course", COURSE, 9500, b),
           "Daytime/evening attendance": pick("Daytime/evening attendance", {1: "daytime", 0: "evening"}, 1, a, "Attendance"),
           "Application mode": pick("Application mode", APPLICATION_MODE, 1, b),
           "Application order": num("Application order", 1, a, "Course choice rank (0 = first)", min_value=0, max_value=9),
           "Admission grade": num("Admission grade", 127.0, b, "Admission grade (0-200)", min_value=0.0, max_value=200.0),
           "Previous qualification": pick("Previous qualification", PREVIOUS, 1, a),
           "Previous qualification (grade)": num("Previous qualification (grade)", 130.0, b,
                                                 "Previous qualification grade (0-200)", min_value=0.0, max_value=200.0),
           "Age at enrollment": num("Age at enrollment", 20, a, min_value=17, max_value=70),
           "Gender": pick("Gender", {0: "female", 1: "male"}, 0, b),
           "Marital status": pick("Marital status", MARITAL, 1, a),
           "Displaced": pick("Displaced", YES_NO, 1, b, "Lives away from home"),
           "Scholarship holder": pick("Scholarship holder", YES_NO, 0, a),
           "Nacionality": 1, "Educational special needs": 0, "International": 0}

    f = form.expander("Finances", expanded=not no_financial)
    a, b = f.columns(2)
    row["Debtor"] = pick("Debtor", YES_NO, 0, a, "Has debts to the university")
    row["Tuition fees up to date"] = pick("Tuition fees up to date", YES_NO, 1, b)

    p = form.expander("Parents")
    a, b = p.columns(2)
    for parent, col in (("Mother", a), ("Father", b)):
        row[f"{parent}'s qualification"] = pick(f"{parent}'s qualification", PARENT_QUAL, 1, col)
        row[f"{parent}'s occupation"] = pick(f"{parent}'s occupation", OCCUPATION, 9, col, f"{parent}'s occupation (UCI code)")

    g = form.expander("First year results", expanded=True)
    for sem, col in zip(("1st", "2nd"), g.columns(2)):
        col.markdown(f"**{sem} semester**")
        for kind, default in (("enrolled", 6), ("approved", 5), ("grade", 12.5), ("evaluations", 8), ("credited", 0),
                              ("without evaluations", 0)):
            name = f"Curricular units {sem} sem ({kind})"
            row[name] = num(name, default, col, CU_LABELS[kind], min_value=type(default)(0),
                            max_value=type(default)(20 if kind == "grade" else 50))
    row["Unemployment rate"], row["Inflation rate"], row["GDP"] = MACRO[year]
    X = pd.DataFrame([row])[COLUMNS]

    proba = pipeline.predict_proba(X)[0]
    result.subheader("Forecast")
    result.metric("Dropout risk", f"{proba[0]:.0%}", help="Probability that the student drops out.")
    for c, pr in zip(classes, proba):
        result.progress(float(pr), text=f"{c}: {pr:.0%}")

    result.subheader("Why this dropout risk")
    result.caption("Red bars raise the risk, blue bars lower it. On the left: the student's value for each factor.")
    pre = pipeline[:-1]
    names = list(pre.get_feature_names_out())
    Xt = pd.DataFrame(np.asarray(pre.transform(X)), columns=names)
    built = pipeline.named_steps["features"].transform(X)
    shown = [built[n].iloc[0] if n in built else Xt[n].iloc[0] for n in names]
    shown[names.index("log_age")] = X["Age at enrollment"].iloc[0]
    sv = shap.TreeExplainer(pipeline.named_steps["model"])(Xt)
    plt.figure()
    shap.plots.waterfall(shap.Explanation(sv.values[0, :, 0], sv.base_values[0, 0], np.round(np.array(shown, dtype=float), 2),
                                          feature_names=[FEATURE_LABELS.get(n, n.replace("Curricular units ", "")) for n in names]),
                         max_display=10, show=False)
    result.pyplot(plt.gcf(), clear_figure=True)

with batch:
    st.write("1. Download the template and fill one row per student (same columns as the UCI dataset).  \n"
             "2. Upload it: you get the 15% of students with the highest dropout risk, ready to contact.")
    st.download_button("Download CSV template", X.head(0).to_csv(index=False).encode(), "students_template.csv",
                       "text/csv")
    file = st.file_uploader("Upload filled CSV", type="csv")
    if file:
        df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        df.insert(0, "Dropout risk", pipeline.predict_proba(df.drop(columns=["Target"], errors="ignore"))[:, 0])
        top = df.sort_values("Dropout risk", ascending=False).head(int(np.ceil(0.15 * len(df))))
        st.write(f"{len(top)} of {len(df)} students to contact first:")
        st.dataframe(top.style.format({"Dropout risk": "{:.0%}"}))
        st.download_button("Download this list", top.to_csv(index=True).encode(), "top15_dropout_risk.csv", "text/csv")
