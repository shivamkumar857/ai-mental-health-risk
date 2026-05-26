import streamlit as st

st.set_page_config(
    page_title="Mental Health Risk Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# regular imports
import os
import re
import warnings
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

warnings.filterwarnings("ignore")


# -----------------------------------------------------------
# dataset - collected and labeled manually
# 5 categories : Normal, Stress, Anxiety, Depression, Crisis
# -----------------------------------------------------------

data_samples = [

    # normal samples
    ("I had a wonderful day spending time with my family", "Normal"),
    ("Feeling grateful and content with life today", "Normal"),
    ("Just finished a great workout, feeling amazing and energized", "Normal"),
    ("Had a productive meeting at work, things are going well", "Normal"),
    ("Really enjoying my new hobby, it keeps me engaged and happy", "Normal"),
    ("Spent the weekend with friends, laughed a lot", "Normal"),
    ("I feel calm and at peace with everything around me", "Normal"),
    ("Life has its challenges but I feel capable of handling them", "Normal"),
    ("Cooked a delicious meal today and feeling proud of myself", "Normal"),
    ("Excited about the new project starting at work next week", "Normal"),
    ("I slept really well last night and woke up refreshed", "Normal"),
    ("Had a great conversation with an old friend today", "Normal"),
    ("Things are not perfect but I am managing fine overall", "Normal"),
    ("I feel motivated to work towards my goals right now", "Normal"),
    ("Enjoyed a peaceful walk in the park this evening", "Normal"),
    ("My mental health is stable and I feel balanced", "Normal"),
    ("Looking forward to the upcoming holiday trip with my family", "Normal"),
    ("I have good support from my friends and family", "Normal"),
    ("Feeling optimistic about the future and my career", "Normal"),
    ("I handled a difficult situation today and feel confident", "Normal"),
    ("Completed all my tasks for the day, feeling accomplished", "Normal"),
    ("I went out with colleagues and had a really fun evening", "Normal"),
    ("Things at home are going smoothly, I feel settled", "Normal"),
    ("I feel happy and fulfilled in my personal life right now", "Normal"),
    ("Started learning a new skill and really enjoying the process", "Normal"),
    ("Feeling thankful for my health and the people around me", "Normal"),
    ("I dealt with some frustration today but bounced back quickly", "Normal"),
    ("Had a minor setback but I know I will be okay", "Normal"),
    ("Enjoying a quiet and peaceful Sunday at home", "Normal"),
    ("Life feels manageable and I am in a good place", "Normal"),
    ("Talked to a close friend about my feelings and felt better", "Normal"),
    ("I am eating well sleeping well and exercising regularly", "Normal"),
    ("Feeling cheerful and light-hearted today", "Normal"),
    ("I have clear goals and I am working towards them steadily", "Normal"),
    ("My relationships are healthy and supportive", "Normal"),
    ("Feeling curious and excited about learning new things", "Normal"),
    ("I am content with where I am in life right now", "Normal"),
    ("Had a relaxing evening reading a book I really enjoy", "Normal"),
    ("Finished a difficult assignment and feeling relieved and happy", "Normal"),
    ("I feel emotionally stable and grounded today", "Normal"),
    ("Had a productive and fulfilling day overall", "Normal"),
    ("I am enjoying the small moments of life lately", "Normal"),
    ("My mood has been consistently positive this week", "Normal"),
    ("I feel connected to the people in my life", "Normal"),
    ("I am managing my responsibilities well and feeling good", "Normal"),
    ("Celebrated a small win today and it made me smile", "Normal"),
    ("I feel capable and confident in my abilities", "Normal"),
    ("Life is good I have no major complaints right now", "Normal"),
    ("I went for a run today and it lifted my spirits", "Normal"),
    ("Feeling peaceful and happy as I end the day", "Normal"),
    ("My work life balance feels healthy right now", "Normal"),
    ("Had a meaningful conversation that left me feeling positive", "Normal"),
    ("I am grateful for the support I have in my life", "Normal"),
    ("Looking back at this week I feel proud of what I did", "Normal"),
    ("I feel like myself today happy and relaxed", "Normal"),
    ("Things are going in the right direction in my life", "Normal"),
    ("I have been sleeping well and waking up with energy", "Normal"),
    ("Feeling joyful and at ease today", "Normal"),
    ("I feel mentally strong and ready to face challenges", "Normal"),
    ("My mind feels clear and I am thinking positively", "Normal"),
    ("I feel loved and valued by the people around me", "Normal"),
    ("Enjoying life and making good memories lately", "Normal"),
    ("I feel safe and secure in my current environment", "Normal"),
    ("Today was an ordinary day but it felt fulfilling", "Normal"),
    ("I feel balanced and in control of my emotions", "Normal"),

    # stress samples
    ("Work deadlines are piling up and I feel overwhelmed", "Stress"),
    ("I have too much on my plate and not enough time", "Stress"),
    ("Struggling to balance work and personal life lately", "Stress"),
    ("I am behind on my assignments and feeling the pressure", "Stress"),
    ("My sleep has been disturbed because of work tension", "Stress"),
    ("I snap at people more easily when I am this stressed", "Stress"),
    ("I have a lot of responsibilities and it feels like too much", "Stress"),
    ("My mind is always racing with things I need to do", "Stress"),
    ("I feel stretched thin trying to manage everything", "Stress"),
    ("There is too much pressure at work and I feel drained", "Stress"),
    ("I cannot seem to catch a break always something new to handle", "Stress"),
    ("Constantly rushing from one task to the next without rest", "Stress"),
    ("Financial pressures are weighing heavily on me right now", "Stress"),
    ("I feel tense and on edge most of the day", "Stress"),
    ("My to do list never ends and it is exhausting", "Stress"),
    ("I am struggling to find time for myself amidst all the demands", "Stress"),
    ("The workload this month has been unusually heavy", "Stress"),
    ("I feel mentally tired from dealing with too many problems at once", "Stress"),
    ("Family and work demands are clashing and it is stressful", "Stress"),
    ("I have been having frequent headaches from the tension", "Stress"),
    ("I feel like I am always playing catch up and never ahead", "Stress"),
    ("The pressure from my boss is becoming hard to handle", "Stress"),
    ("I am not sleeping enough because of all the stress", "Stress"),
    ("My appetite has changed due to the constant pressure", "Stress"),
    ("I feel irritable and short tempered when stressed like this", "Stress"),
    ("There is a big exam coming up and I am feeling the pressure", "Stress"),
    ("My shoulders and neck are always tense from stress", "Stress"),
    ("I wish I could just take a long break and reset", "Stress"),
    ("Too many things are happening at once and I feel overwhelmed", "Stress"),
    ("I feel stressed about money and my future plans", "Stress"),
    ("My productivity drops when I am under this much stress", "Stress"),
    ("I often forget things because my mind is so overloaded", "Stress"),
    ("Dealing with a difficult family situation and it adds stress", "Stress"),
    ("I feel tense and nervous about an upcoming presentation", "Stress"),
    ("My social life has suffered because I am too stressed to go out", "Stress"),
    ("I feel like I am juggling too many things and will drop them all", "Stress"),
    ("Work stress follows me home and I cannot switch off", "Stress"),
    ("My mind does not stop even when I try to relax", "Stress"),
    ("I feel overwhelmed by the sheer number of responsibilities I have", "Stress"),
    ("The constant pressure is making me feel depleted", "Stress"),
    ("I need a holiday but cannot afford to take one right now", "Stress"),
    ("My stress levels have been consistently high this month", "Stress"),
    ("I feel rushed all the time and never settled", "Stress"),
    ("The demands on my time are more than I can handle comfortably", "Stress"),
    ("I am struggling to focus because of all the stress", "Stress"),
    ("I feel overwhelmed by expectations from multiple directions", "Stress"),
    ("Everything feels urgent and I cannot prioritise properly", "Stress"),
    ("My body feels the tension even when my mind tries to relax", "Stress"),
    ("I am worried about not meeting deadlines at work", "Stress"),
    ("The pressure is manageable but it is definitely affecting me", "Stress"),
    ("I feel like I am running on empty most of the time", "Stress"),
    ("I am coping but only just the stress is real", "Stress"),
    ("My nervous energy is high and I feel restless", "Stress"),
    ("I feel tense about a conflict I had with a colleague", "Stress"),
    ("I am stressed but I know this phase will pass", "Stress"),
    ("My workload has doubled in the last few weeks", "Stress"),
    ("I am under pressure but managing to hold things together", "Stress"),
    ("Stress is affecting my concentration at work", "Stress"),
    ("I feel behind and it is creating anxiety for me", "Stress"),
    ("Work has been draining and I feel burnt out", "Stress"),
    ("I feel tense about upcoming changes in my job", "Stress"),
    ("My stress is visible and people around me have noticed", "Stress"),
    ("The pressure feels heavy but I believe I can get through it", "Stress"),
    ("I feel stressed but I have not lost hope", "Stress"),
    ("My mind keeps going back to unresolved problems", "Stress"),

    # anxiety samples
    ("I cannot stop worrying about everything that could go wrong", "Anxiety"),
    ("My heart races for no apparent reason and it scares me", "Anxiety"),
    ("I feel anxious all the time even when there is nothing specific", "Anxiety"),
    ("I keep imagining worst case scenarios happening", "Anxiety"),
    ("I have been avoiding social situations because of fear", "Anxiety"),
    ("My mind constantly catastrophises even small problems", "Anxiety"),
    ("I feel a sense of dread when I think about the future", "Anxiety"),
    ("I am scared something terrible is about to happen", "Anxiety"),
    ("I feel restless and on edge most of the day", "Anxiety"),
    ("My anxiety makes it hard to concentrate on anything", "Anxiety"),
    ("I have frequent panic attacks that leave me shaking", "Anxiety"),
    ("I sweat and tremble when I have to face social situations", "Anxiety"),
    ("I worry constantly about my health even without symptoms", "Anxiety"),
    ("Leaving the house feels overwhelming and frightening", "Anxiety"),
    ("I overthink everything to the point of paralysis", "Anxiety"),
    ("The feeling of impending doom follows me everywhere", "Anxiety"),
    ("My breathing becomes shallow when I feel anxious", "Anxiety"),
    ("I feel like I am always waiting for something bad to happen", "Anxiety"),
    ("I cannot relax because my mind will not stop racing", "Anxiety"),
    ("Anxiety has taken over my life and is limiting what I can do", "Anxiety"),
    ("I am constantly worried about making mistakes and being judged", "Anxiety"),
    ("I feel nervous and jittery most of the time", "Anxiety"),
    ("My anxiety is so bad that I sometimes cannot leave my bed", "Anxiety"),
    ("I feel a physical tightness in my chest when anxious", "Anxiety"),
    ("Even small decisions feel huge and terrifying to me", "Anxiety"),
    ("I cannot sleep because my anxious thoughts keep me awake", "Anxiety"),
    ("I feel disconnected from reality during my anxiety attacks", "Anxiety"),
    ("Going to a crowded place fills me with dread", "Anxiety"),
    ("I have cancelled plans multiple times because of anxiety", "Anxiety"),
    ("I feel like something is seriously wrong even when it is not", "Anxiety"),
    ("My anxiety makes me feel like I am going crazy", "Anxiety"),
    ("I am constantly seeking reassurance from others to feel okay", "Anxiety"),
    ("I feel hyper vigilant always scanning for danger", "Anxiety"),
    ("Anxiety is stopping me from living the life I want", "Anxiety"),
    ("I worry about my family constantly even when they are fine", "Anxiety"),
    ("I feel dizzy and nauseous during anxiety episodes", "Anxiety"),
    ("My fear of failure keeps me from even trying new things", "Anxiety"),
    ("I have intrusive thoughts that I cannot control or stop", "Anxiety"),
    ("I feel anxious about being anxious it is a vicious cycle", "Anxiety"),
    ("Social situations feel exhausting and frightening to me", "Anxiety"),
    ("I fear losing control in public and it stops me from going out", "Anxiety"),
    ("My hands shake when I feel very anxious", "Anxiety"),
    ("I feel like the walls are closing in on me during attacks", "Anxiety"),
    ("I am afraid of many things that others find normal", "Anxiety"),
    ("Anxiety has affected my performance at work significantly", "Anxiety"),
    ("I feel overwhelmed by fear and cannot think clearly", "Anxiety"),
    ("I am scared of being judged or rejected by people", "Anxiety"),
    ("Even thinking about certain situations causes me panic", "Anxiety"),
    ("I avoid driving because it triggers severe anxiety for me", "Anxiety"),
    ("My anxiety feels like a constant buzzing I cannot switch off", "Anxiety"),
    ("I feel tense and fearful for no specific reason", "Anxiety"),
    ("My anxiety makes me feel like a prisoner in my own home", "Anxiety"),
    ("I have irrational fears that I know are not logical but cannot stop", "Anxiety"),
    ("I feel mentally and physically exhausted from constant worry", "Anxiety"),
    ("My heart pounds and I feel like I am having a heart attack", "Anxiety"),
    ("I am afraid of what people think of me all the time", "Anxiety"),
    ("Anxiety has taken away my sense of peace and safety", "Anxiety"),
    ("I feel trapped by my fears and do not know how to escape", "Anxiety"),
    ("Simple things like answering a phone call fill me with dread", "Anxiety"),
    ("I feel vulnerable and unsafe in the world", "Anxiety"),
    ("My anxiety stops me from forming meaningful relationships", "Anxiety"),
    ("I am terrified of making the wrong choice in any situation", "Anxiety"),
    ("I feel like something inside me is always on high alert", "Anxiety"),
    ("My anxiety is getting worse and harder to manage", "Anxiety"),
    ("I feel like I am always one step away from a breakdown", "Anxiety"),

    # depression samples
    ("I feel completely hopeless and empty inside", "Depression"),
    ("Nothing brings me joy anymore everything seems pointless", "Depression"),
    ("I have no motivation to do anything at all", "Depression"),
    ("I wake up every morning feeling heavy and without purpose", "Depression"),
    ("I cannot remember the last time I truly felt happy", "Depression"),
    ("I feel like a burden to everyone around me", "Depression"),
    ("Getting out of bed is the hardest thing I do each day", "Depression"),
    ("I have withdrawn from all my friends and family", "Depression"),
    ("I feel numb like I cannot feel anything at all", "Depression"),
    ("Everything requires enormous effort and I have none to give", "Depression"),
    ("I feel invisible and like no one cares about me", "Depression"),
    ("My future looks completely dark and bleak to me", "Depression"),
    ("I have stopped enjoying things that used to make me happy", "Depression"),
    ("I feel ashamed of who I am and what I have become", "Depression"),
    ("I cry without knowing why the sadness is overwhelming", "Depression"),
    ("I feel trapped in a darkness I cannot find my way out of", "Depression"),
    ("I am always exhausted no matter how much I sleep", "Depression"),
    ("I have not left my room in days I cannot face the world", "Depression"),
    ("I feel like I am watching my life from a distance", "Depression"),
    ("I have no appetite and cannot bring myself to eat properly", "Depression"),
    ("I feel unloved and unworthy of love or happiness", "Depression"),
    ("Everything I do feels meaningless and futile", "Depression"),
    ("I have lost interest in my appearance and stopped caring", "Depression"),
    ("I feel like a failure in every aspect of my life", "Depression"),
    ("My thoughts are dark and I cannot seem to control them", "Depression"),
    ("I feel like nobody would miss me if I was gone", "Depression"),
    ("I have stopped communicating with people I care about", "Depression"),
    ("I feel empty inside like something essential is missing", "Depression"),
    ("My depression has made it impossible to function normally", "Depression"),
    ("I feel like I am drowning in sadness and cannot come up", "Depression"),
    ("I have no hope that things will ever get better", "Depression"),
    ("I feel detached from life and from the people around me", "Depression"),
    ("My self esteem has completely crumbled away", "Depression"),
    ("I feel like I am barely surviving each day", "Depression"),
    ("Everything feels grey and without colour or meaning", "Depression"),
    ("I cannot concentrate or make simple decisions anymore", "Depression"),
    ("I feel invisible to the world and no one notices my pain", "Depression"),
    ("I have given up on my goals and dreams entirely", "Depression"),
    ("I feel worthless and like my existence does not matter", "Depression"),
    ("My depression has stolen everything I used to enjoy", "Depression"),
    ("I feel unbearably sad every single day without relief", "Depression"),
    ("I have stopped taking care of myself because it feels pointless", "Depression"),
    ("I feel like the world would be fine without me in it", "Depression"),
    ("I am consumed by feelings of guilt and regret", "Depression"),
    ("I cannot see any light at the end of this darkness", "Depression"),
    ("I feel like I am just going through the motions of living", "Depression"),
    ("My energy is completely gone and I have no will to fight", "Depression"),
    ("I have been sleeping too much to avoid facing the day", "Depression"),
    ("I feel alone even when surrounded by people who care", "Depression"),
    ("My depression is so heavy I cannot imagine feeling better", "Depression"),
    ("I feel like I am disappearing and no one can see it", "Depression"),
    ("I have no interest in the future or what it might bring", "Depression"),
    ("I feel defeated and broken beyond repair", "Depression"),
    ("My sadness has no name it is just always there", "Depression"),
    ("I feel like I cannot connect with anyone or anything", "Depression"),
    ("I have stopped doing things that used to define me", "Depression"),
    ("I feel like a hollow shell of the person I used to be", "Depression"),
    ("My depression makes me feel permanently disconnected", "Depression"),
    ("I feel trapped in my own mind with no way out", "Depression"),
    ("I am struggling to find any reason to keep going", "Depression"),
    ("Everything confirms I am a failure and always will be", "Depression"),
    ("I feel like giving up on everything including myself", "Depression"),
    ("I wake up wishing I had not woken up at all", "Depression"),
    ("I feel completely alone in a way that words cannot describe", "Depression"),
    ("I have lost my sense of identity and do not know who I am", "Depression"),

    # crisis samples
    ("I do not see any reason to continue living", "Crisis"),
    ("I have been thinking about ending my life", "Crisis"),
    ("The thought of suicide brings me a sense of relief", "Crisis"),
    ("I have been researching ways to hurt myself", "Crisis"),
    ("I feel like dying is the only solution to my pain", "Crisis"),
    ("I cannot see any way forward and want to disappear", "Crisis"),
    ("I have written letters saying goodbye to people I love", "Crisis"),
    ("I am in so much pain that death feels like a mercy", "Crisis"),
    ("I have thought about how I would take my own life", "Crisis"),
    ("I feel like my family would be better off without me", "Crisis"),
    ("I have no reason left to stay alive", "Crisis"),
    ("The idea of not existing anymore is comforting to me", "Crisis"),
    ("I have been hurting myself to cope with the pain", "Crisis"),
    ("I do not want to wake up tomorrow", "Crisis"),
    ("I have made plans to end my life", "Crisis"),
    ("I feel like I am beyond any help or saving", "Crisis"),
    ("I want to disappear and not exist anymore", "Crisis"),
    ("I have been cutting myself to feel something", "Crisis"),
    ("The pain is so unbearable I cannot go on living with it", "Crisis"),
    ("I have given away my belongings because I plan to die", "Crisis"),
    ("I feel hopeless helpless and completely alone with no way out", "Crisis"),
    ("I am in a mental health crisis and cannot cope anymore", "Crisis"),
    ("I have put things in order because I do not plan to be here", "Crisis"),
    ("I want to fall asleep and never wake up again", "Crisis"),
    ("I have been thinking about hurting myself every day", "Crisis"),
    ("I feel like a burden and everyone would be better if I was gone", "Crisis"),
    ("I cannot see any future for myself only darkness and pain", "Crisis"),
    ("I have lost the will to live and see no point in trying", "Crisis"),
    ("The only thought that brings relief is thinking about dying", "Crisis"),
    ("I have overdosed before and I am thinking about doing it again", "Crisis"),
    ("I feel worthless hopeless and completely without purpose", "Crisis"),
    ("I am actively thinking about suicide on a daily basis", "Crisis"),
    ("I feel like ending it all is the kindest thing I can do", "Crisis"),
    ("I have been stockpiling medication just in case", "Crisis"),
    ("I cannot stop the thoughts of self harm and suicide", "Crisis"),
    ("I feel completely beyond repair and do not want help", "Crisis"),
    ("I just want the pain to stop even if that means dying", "Crisis"),
    ("I have said goodbye to important people in subtle ways", "Crisis"),
    ("I do not believe I deserve to live anymore", "Crisis"),
    ("I am in crisis and do not know how to ask for help", "Crisis"),
    ("I feel completely shattered and cannot see a reason to continue", "Crisis"),
    ("The thought of being dead feels peaceful to me", "Crisis"),
    ("I cannot bear another day of feeling this way", "Crisis"),
    ("I have been harming myself regularly and hiding it", "Crisis"),
    ("I feel like I am at the end of my rope with nowhere to go", "Crisis"),
    ("I have been thinking about jumping from somewhere high", "Crisis"),
    ("Every morning I wake up I wish I had died in my sleep", "Crisis"),
    ("I am planning to hurt myself and I am scared of myself", "Crisis"),
    ("I have never felt this much despair in my entire life", "Crisis"),
    ("I feel completely invisible and want to cease to exist", "Crisis"),
    ("I have thought about ending my suffering permanently", "Crisis"),
    ("I am scared I might act on my thoughts of self harm", "Crisis"),
    ("I feel so empty inside that nothing matters anymore", "Crisis"),
    ("I cannot imagine surviving another week like this one", "Crisis"),
    ("I have been having violent thoughts about hurting myself", "Crisis"),
    ("I feel like I am a mistake that should never have existed", "Crisis"),
    ("I am at the lowest point of my life and see no way up", "Crisis"),
    ("I feel like dying is the most logical solution right now", "Crisis"),
    ("I am terrified of my own thoughts and what I might do", "Crisis"),
    ("I have reached a point where I cannot hold on any longer", "Crisis"),
    ("I need immediate help I am thinking of ending my life", "Crisis"),
]


# PHQ9 and GAD7 clinical questions
phq9_qs = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself or that you are a failure",
    "Trouble concentrating on things like reading or watching TV",
    "Moving or speaking so slowly that others noticed or being fidgety",
    "Thoughts that you would be better off dead or of hurting yourself",
]

gad7_qs = [
    "Feeling nervous, anxious, or on edge",
    "Not being able to stop or control worrying",
    "Worrying too much about different things",
    "Trouble relaxing",
    "Being so restless that it is hard to sit still",
    "Becoming easily annoyed or irritable",
    "Feeling afraid as if something awful might happen",
]

freq_options = [
    "Not at all (0)",
    "Several days (1)",
    "More than half the days (2)",
    "Nearly every day (3)",
]

label_order = ["Normal", "Stress", "Anxiety", "Depression", "Crisis"]
saved_model_path = "mh_model.pkl"


# -----------------------------------------------------------
# text cleaning function
# -----------------------------------------------------------
def clean_text(txt):
    txt = txt.lower().strip()
    txt = re.sub(r"[^a-z\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt


# -----------------------------------------------------------
# build the ML pipeline
# model = TF-IDF + ensemble of 3 classifiers
# -----------------------------------------------------------
def make_model():
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        sublinear_tf=True,
        preprocessor=clean_text
    )

    # three classifiers - soft voting gives better results
    clf1 = LogisticRegression(max_iter=1000, C=1.5, solver="lbfgs", random_state=42)
    clf2 = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
    clf3 = CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0, random_state=42), cv=3)

    combo = VotingClassifier(
        estimators=[("lr", clf1), ("rf", clf2), ("svm", clf3)],
        voting="soft"
    )

    full_pipeline = Pipeline([("tfidf", vec), ("model", combo)])
    return full_pipeline


# -----------------------------------------------------------
# training function
# -----------------------------------------------------------
def run_training():
    all_texts  = [t for t, _ in data_samples]
    all_labels = [l for _, l in data_samples]

    x_train, x_test, y_train, y_test = train_test_split(
        all_texts, all_labels,
        test_size=0.2,
        random_state=42,
        stratify=all_labels
    )

    pipeline = make_model()
    pipeline.fit(x_train, y_train)

    preds = pipeline.predict(x_test)
    cv_scores = cross_val_score(pipeline, all_texts, all_labels, cv=5, scoring="accuracy")

    stats = {
        "acc":        round(accuracy_score(y_test, preds) * 100, 2),
        "cv_avg":     round(cv_scores.mean() * 100, 2),
        "cv_spread":  round(cv_scores.std() * 100, 2),
        "per_class":  classification_report(y_test, preds, output_dict=True),
        "conf_mat":   confusion_matrix(y_test, preds, labels=label_order).tolist(),
        "n_train":    len(x_train),
        "n_test":     len(x_test),
    }

    joblib.dump({"pipeline": pipeline, "stats": stats}, saved_model_path)
    return pipeline, stats


# -----------------------------------------------------------
# load model if already saved, else train fresh
# -----------------------------------------------------------
def get_pipeline():
    if os.path.exists(saved_model_path):
        try:
            saved = joblib.load(saved_model_path)
            return saved["pipeline"], saved["stats"]
        except Exception:
            pass
    return run_training()


# -----------------------------------------------------------
# prediction function
# -----------------------------------------------------------
def run_predict(pipeline, input_text):
    cleaned = clean_text(input_text)
    prediction = pipeline.predict([cleaned])[0]
    probas     = pipeline.predict_proba([cleaned])[0]
    classes    = pipeline.classes_

    prob_dict = {c: round(float(p) * 100, 1) for c, p in zip(classes, probas)}
    for c in label_order:
        prob_dict.setdefault(c, 0.0)

    # weighted risk score 0 to 100
    risk_weights = {"Normal": 0, "Stress": 25, "Anxiety": 50, "Depression": 75, "Crisis": 100}
    risk_val = int(min(max(
        sum((prob_dict[c] / 100) * w for c, w in risk_weights.items()), 0
    ), 100))

    return {
        "label":      prediction,
        "risk":       risk_val,
        "probs":      prob_dict,
        "confidence": round(max(probas) * 100, 1),
        "tips":       get_tips(prediction),
    }


# -----------------------------------------------------------
# PHQ-9 scoring
# -----------------------------------------------------------
def calc_phq9(responses):
    total = sum(responses)
    if total <= 4:
        sev, clr = "Minimal depression", "#28a745"
    elif total <= 9:
        sev, clr = "Mild depression", "#ffc107"
    elif total <= 14:
        sev, clr = "Moderate depression", "#fd7e14"
    elif total <= 19:
        sev, clr = "Moderately severe depression", "#dc3545"
    else:
        sev, clr = "Severe depression", "#6f0000"
    return {"score": total, "max": 27, "label": sev, "color": clr}


# -----------------------------------------------------------
# GAD-7 scoring
# -----------------------------------------------------------
def calc_gad7(responses):
    total = sum(responses)
    if total <= 4:
        sev, clr = "Minimal anxiety", "#28a745"
    elif total <= 9:
        sev, clr = "Mild anxiety", "#ffc107"
    elif total <= 14:
        sev, clr = "Moderate anxiety", "#fd7e14"
    else:
        sev, clr = "Severe anxiety", "#dc3545"
    return {"score": total, "max": 21, "label": sev, "color": clr}


# -----------------------------------------------------------
# combined score formula
# 40% text model + 35% PHQ9 + 25% GAD7
# -----------------------------------------------------------
def final_score(phq_score, gad_score, text_score):
    phq_norm = (phq_score / 27) * 100
    gad_norm = (gad_score / 21) * 100
    result   = 0.40 * text_score + 0.35 * phq_norm + 0.25 * gad_norm
    return int(min(max(result, 0), 100))


# -----------------------------------------------------------
# recommendations per category
# -----------------------------------------------------------
def get_tips(category):
    tips_map = {
        "Normal": [
            "Keep up your healthy routines — they are working.",
            "Continue building strong social connections.",
            "Practice mindfulness or gratitude journalling.",
            "Regular exercise sustains positive mental health.",
        ],
        "Stress": [
            "Try the Pomodoro time management technique.",
            "Take regular short breaks during work.",
            "Practice 4-7-8 breathing: Inhale 4s, Hold 7s, Exhale 8s.",
            "Talk to a trusted friend about what you are going through.",
            "Reduce caffeine and improve your sleep routine.",
        ],
        "Anxiety": [
            "Consider speaking with a counsellor or therapist.",
            "Practice progressive muscle relaxation daily.",
            "Try CBT journalling to challenge anxious thoughts.",
            "Limit social media and news consumption.",
            "Regular physical activity significantly reduces anxiety.",
        ],
        "Depression": [
            "Please reach out to a mental health professional soon.",
            "Talk to someone you trust — you do not have to face this alone.",
            "Try to maintain a basic daily routine even when it feels hard.",
            "Avoid isolation — small social interactions help.",
            "iCall helpline India: 9152987821",
            "Vandrevala Foundation 24x7: 1860-2662-345",
        ],
        "Crisis": [
            "Please seek IMMEDIATE help — you are not alone.",
            "iCall India: 9152987821",
            "Vandrevala Foundation India 24x7: 1860-2662-345",
            "NIMHANS Bangalore: 080-46110007",
            "Go to your nearest emergency room or call someone right now.",
        ],
    }
    return tips_map.get(category, [])


# -----------------------------------------------------------
# custom CSS styling
# -----------------------------------------------------------
st.markdown("""
<style>
    .top-bar {
        background: linear-gradient(135deg, #667eea, #764ba2);
        padding: 28px 36px;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 24px;
    }
    .top-bar h1 { margin: 0; font-size: 2rem; }
    .top-bar p  { margin: 6px 0 0; opacity: 0.85; }

    .stat-box {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        border: 1px solid #dee2e6;
    }
    .stat-box h3 { margin: 0; font-size: 1.8rem; }
    .stat-box p  { margin: 4px 0 0; color: #6c757d; font-size: .85rem; }

    .result-box {
        padding: 16px 20px;
        border-radius: 12px;
        text-align: center;
        font-weight: 600;
        font-size: 1.05rem;
        margin-bottom: 14px;
    }
    .r-normal   { background: #d4edda; border: 2px solid #28a745; color: #155724; }
    .r-stress   { background: #fff3cd; border: 2px solid #ffc107; color: #856404; }
    .r-anxiety  { background: #ffe5d0; border: 2px solid #fd7e14; color: #7d3e0d; }
    .r-depress  { background: #f8d7da; border: 2px solid #dc3545; color: #721c24; }
    .r-crisis   { background: #6f0000; border: 2px solid #f5c6cb; color: white;   }

    .q-item {
        background: #f0f4ff;
        padding: 12px 16px;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin-bottom: 8px;
        font-weight: 500;
    }
    .alert-crisis {
        background: #6f0000;
        color: white;
        padding: 18px;
        border-radius: 12px;
        margin: 12px 0;
        text-align: center;
        font-size: 1.05rem;
    }
    .note-box {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 10px 16px;
        font-size: .82rem;
        color: #856404;
        margin-top: 12px;
    }
    .block-container { padding-top: 1.5rem !important; }
    div[data-testid="stSidebar"] { background: #f0f2f6; }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------
# load / train model on first run (cached after that)
# -----------------------------------------------------------
@st.cache_resource(show_spinner="Training model, please wait...")
def init_model():
    return get_pipeline()

pipeline, model_stats = init_model()


# -----------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 Mental Health AI")
    st.markdown("---")

    current_page = st.radio(
        "Go to",
        ["🏠 Home", "📝 Text Analysis", "📋 Health Quiz", "📊 Dashboard", "📚 Resources"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### Model Stats")
    if model_stats:
        st.metric("Test Accuracy",    f"{model_stats.get('acc', '—')}%")
        st.metric("CV Accuracy",      f"{model_stats.get('cv_avg', '—')}%")
        st.metric("Training Samples", model_stats.get("n_train", "—"))

    st.markdown("---")
    st.markdown(
        '<div class="note-box">⚠️ For educational use only.<br>Not a medical diagnosis tool.</div>',
        unsafe_allow_html=True
    )


# -----------------------------------------------------------
# chart helpers
# -----------------------------------------------------------
def make_gauge(score_val, title_txt="Risk Score"):
    bar_color = (
        "#28a745" if score_val < 20 else
        "#ffc107" if score_val < 40 else
        "#fd7e14" if score_val < 60 else
        "#dc3545" if score_val < 80 else
        "#6f0000"
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score_val,
        title={"text": title_txt, "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": bar_color},
            "steps": [
                {"range": [0,  20], "color": "#d4edda"},
                {"range": [20, 40], "color": "#fff3cd"},
                {"range": [40, 60], "color": "#ffe5d0"},
                {"range": [60, 80], "color": "#f8d7da"},
                {"range": [80,100], "color": "#f5c6cb"},
            ],
        },
        number={"suffix": "/100"},
    ))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def make_bar_chart(prob_data):
    cats   = label_order
    colors = ["#28a745", "#ffc107", "#fd7e14", "#dc3545", "#6f0000"]
    vals   = [prob_data.get(c, 0) for c in cats]

    fig = go.Figure(go.Bar(
        x=cats, y=vals,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in vals],
        textposition="outside"
    ))
    fig.update_layout(
        title="Category-wise probability (%)",
        yaxis=dict(range=[0, 115], title="Probability (%)"),
        height=300,
        margin=dict(l=30, r=30, t=50, b=30),
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def make_result_card(label, score):
    css_class = {
        "Normal":     "r-normal",
        "Stress":     "r-stress",
        "Anxiety":    "r-anxiety",
        "Depression": "r-depress",
        "Crisis":     "r-crisis",
    }.get(label, "r-normal")

    emoji = {
        "Normal": "🟢", "Stress": "🟡", "Anxiety": "🟠",
        "Depression": "🔴", "Crisis": "🆘"
    }.get(label, "")

    risk_label = {
        "Normal": "Low", "Stress": "Mild", "Anxiety": "Moderate",
        "Depression": "High", "Crisis": "Critical"
    }.get(label, "")

    return (
        f'<div class="result-box {css_class}">'
        f'{emoji} &nbsp; <strong>Result: {label}</strong>'
        f' &nbsp;|&nbsp; {risk_label} Risk'
        f' &nbsp;|&nbsp; Score: {score}/100'
        f'</div>'
    )


# ============================================================
# PAGE 1 — HOME
# ============================================================
if current_page == "🏠 Home":

    st.markdown("""
    <div class="top-bar">
        <h1>🧠 AI-Powered Mental Health Risk Detection</h1>
        <p>Machine Learning + NLP + PHQ-9 / GAD-7 Clinical Scales — Final Year Project</p>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    stats_display = [
        ("321+",                              "Training samples"),
        ("5",                                 "Risk categories"),
        (f"{model_stats.get('acc', '—')}%",  "Model accuracy"),
        ("2",                                 "Clinical questionnaires"),
    ]
    for col, (num, lbl) in zip([col1, col2, col3, col4], stats_display):
        with col:
            st.markdown(
                f'<div class="stat-box"><h3>{num}</h3><p>{lbl}</p></div>',
                unsafe_allow_html=True
            )

    st.markdown("---")
    st.subheader("How it works")
    steps = [
        ("📝 Step 1", "Type how you are feeling in your own words"),
        ("🤖 Step 2", "AI model analyses text using NLP and ML"),
        ("📋 Step 3", "Complete PHQ-9 and GAD-7 questionnaires"),
        ("📊 Step 4", "Get combined risk score and recommendations"),
    ]
    for col, (step, desc) in zip(st.columns(4), steps):
        with col:
            st.info(f"**{step}**\n\n{desc}")

    st.markdown("---")
    st.subheader("Risk categories explained")
    cat_info = [
        ("🟢 Normal",     "#d4edda", "Low risk — mentally stable"),
        ("🟡 Stress",     "#fff3cd", "Mild — work or life pressure"),
        ("🟠 Anxiety",    "#ffe5d0", "Moderate — anxiety symptoms"),
        ("🔴 Depression", "#f8d7da", "High — needs attention"),
        ("🆘 Crisis",     "#f5c6cb", "Critical — seek help now"),
    ]
    for col, (name, bg, desc) in zip(st.columns(5), cat_info):
        with col:
            st.markdown(
                f'<div style="background:{bg}; padding:14px; border-radius:10px; text-align:center;">'
                f'<strong>{name}</strong><br><small>{desc}</small></div>',
                unsafe_allow_html=True
            )

    st.markdown("---")
    st.markdown(
        '<div class="note-box">⚠️ <strong>Disclaimer:</strong> This tool is for educational and informational '
        'purposes only. It does not provide clinical diagnosis. Please consult a qualified mental health '
        'professional if you are in distress.</div>',
        unsafe_allow_html=True
    )


# ============================================================
# PAGE 2 — TEXT ANALYSIS
# ============================================================
elif current_page == "📝 Text Analysis":

    st.title("📝 Text Analysis")
    st.write("Write how you are feeling and the model will classify it into a risk category.")

    with st.expander("📌 Sample inputs — click to fill"):
        sample_inputs = {
            "Normal":     "I had a productive day and feeling very positive about life.",
            "Stress":     "Work deadlines are piling up and I feel overwhelmed by everything.",
            "Anxiety":    "I cannot stop worrying, my heart races and I feel scared of everything.",
            "Depression": "I feel completely hopeless and empty. Nothing brings me joy anymore.",
            "Crisis":     "I do not see any reason to continue, the pain is unbearable.",
        }
        for k, v in sample_inputs.items():
            if st.button(f'{k}  —  "{v[:55]}..."', key=f"sample_{k}"):
                st.session_state["input_text"] = v

    user_input = st.text_area(
        "Your thoughts or feelings",
        value=st.session_state.get("input_text", ""),
        height=150,
        placeholder="Write 2 to 5 sentences about how you have been feeling lately..."
    )

    btn_col1, btn_col2 = st.columns([4, 1])
    go_btn    = btn_col1.button("🔍 Analyse Text", type="primary", use_container_width=True)
    clear_btn = btn_col2.button("🗑️ Clear", use_container_width=True)

    if clear_btn:
        st.session_state["input_text"] = ""
        st.rerun()

    if go_btn:
        if not user_input.strip():
            st.warning("Please write something before clicking Analyse.")
        else:
            with st.spinner("Analysing..."):
                output = run_predict(pipeline, user_input)

            pred_label  = output["label"]
            risk_number = output["risk"]

            # show crisis alert if needed
            if pred_label == "Crisis":
                st.markdown(
                    '<div class="alert-crisis">🆘 <strong>CRISIS DETECTED</strong> — '
                    'Please call a helpline immediately. You are not alone. '
                    'iCall: 9152987821</div>',
                    unsafe_allow_html=True
                )

            st.markdown(make_result_card(pred_label, risk_number), unsafe_allow_html=True)

            left, right = st.columns(2)
            with left:
                st.plotly_chart(make_gauge(risk_number, "Risk Score"), use_container_width=True)
            with right:
                st.plotly_chart(make_bar_chart(output["probs"]), use_container_width=True)

            st.metric("Model Confidence", f"{output['confidence']}%")

            st.subheader("Recommendations")
            for tip in output["tips"]:
                # helpline numbers shown in red
                if any(ch.isdigit() for ch in tip[:6]) or tip.startswith("Please seek"):
                    st.error(tip)
                else:
                    st.success(tip)

            st.session_state["last_result"] = output


# ============================================================
# PAGE 3 — HEALTH QUIZ
# ============================================================
elif current_page == "📋 Health Quiz":

    st.title("📋 Mental Health Questionnaire")
    st.write("Clinically validated scales — PHQ-9 for depression, GAD-7 for anxiety.")

    phq_tab, gad_tab = st.tabs(["PHQ-9  —  Depression", "GAD-7  —  Anxiety"])

    # PHQ-9
    with phq_tab:
        st.info("**PHQ-9** — Over the past 2 weeks, how often were you bothered by the following:")

        phq_answers = []
        for idx, question in enumerate(phq9_qs):
            st.markdown(f'<div class="q-item">Q{idx+1}. {question}</div>', unsafe_allow_html=True)
            ans = st.radio(
                f"phq_q{idx}",
                freq_options,
                horizontal=True,
                label_visibility="collapsed",
                key=f"phq_q_{idx}"
            )
            phq_answers.append(freq_options.index(ans))

        if st.button("Get PHQ-9 Score", type="primary", key="phq_submit"):
            phq_result = calc_phq9(phq_answers)
            st.session_state["phq_result"]  = phq_result
            st.session_state["phq_answers"] = phq_answers

            phq_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=phq_result["score"],
                title={"text": "PHQ-9 Score"},
                gauge={
                    "axis": {"range": [0, 27]},
                    "bar":  {"color": phq_result["color"]},
                    "steps": [
                        {"range": [0,  4], "color": "#d4edda"},
                        {"range": [4,  9], "color": "#fff3cd"},
                        {"range": [9, 14], "color": "#ffe5d0"},
                        {"range": [14,19], "color": "#f8d7da"},
                        {"range": [19,27], "color": "#f5c6cb"},
                    ],
                },
                number={"suffix": "/27"},
            ))
            phq_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(phq_gauge, use_container_width=True)

            st.markdown(
                f'<div class="result-box" style="background:{phq_result["color"]}22; '
                f'border: 2px solid {phq_result["color"]}; color: #222;">'
                f'PHQ-9 Score: {phq_result["score"]}/27 — {phq_result["label"]}</div>',
                unsafe_allow_html=True
            )

    # GAD-7
    with gad_tab:
        st.info("**GAD-7** — Over the past 2 weeks, how often were you bothered by the following:")

        gad_answers = []
        for idx, question in enumerate(gad7_qs):
            st.markdown(f'<div class="q-item">Q{idx+1}. {question}</div>', unsafe_allow_html=True)
            ans = st.radio(
                f"gad_q{idx}",
                freq_options,
                horizontal=True,
                label_visibility="collapsed",
                key=f"gad_q_{idx}"
            )
            gad_answers.append(freq_options.index(ans))

        if st.button("Get GAD-7 Score", type="primary", key="gad_submit"):
            gad_result = calc_gad7(gad_answers)
            st.session_state["gad_result"]  = gad_result
            st.session_state["gad_answers"] = gad_answers

            gad_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=gad_result["score"],
                title={"text": "GAD-7 Score"},
                gauge={
                    "axis": {"range": [0, 21]},
                    "bar":  {"color": gad_result["color"]},
                    "steps": [
                        {"range": [0,  4], "color": "#d4edda"},
                        {"range": [4,  9], "color": "#fff3cd"},
                        {"range": [9, 14], "color": "#ffe5d0"},
                        {"range": [14,21], "color": "#f8d7da"},
                    ],
                },
                number={"suffix": "/21"},
            ))
            gad_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(gad_gauge, use_container_width=True)

            st.markdown(
                f'<div class="result-box" style="background:{gad_result["color"]}22; '
                f'border: 2px solid {gad_result["color"]}; color: #222;">'
                f'GAD-7 Score: {gad_result["score"]}/21 — {gad_result["label"]}</div>',
                unsafe_allow_html=True
            )

    # combined result shown if both quizzes done
    if "phq_result" in st.session_state and "gad_result" in st.session_state:
        st.markdown("---")
        st.subheader("Combined Result")

        p_score = st.session_state["phq_result"]["score"]
        g_score = st.session_state["gad_result"]["score"]
        t_score = st.session_state.get("last_result", {}).get("risk", 0)

        combo_score = final_score(p_score, g_score, t_score)

        c1, c2, c3 = st.columns(3)
        c1.metric("PHQ-9",         f"{p_score}/27")
        c2.metric("GAD-7",         f"{g_score}/21")
        c3.metric("Combined Risk", f"{combo_score}/100")

        st.plotly_chart(make_gauge(combo_score, "Combined Risk Score"), use_container_width=True)
        st.session_state["combo_score"] = combo_score


# ============================================================
# PAGE 4 — DASHBOARD
# ============================================================
elif current_page == "📊 Dashboard":

    st.title("📊 Dashboard")
    tab_model, tab_user = st.tabs(["Model Performance", "Your Results"])

    with tab_model:
        if model_stats:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Test Accuracy",   f"{model_stats.get('acc',    '—')}%")
            m2.metric("CV Accuracy",     f"{model_stats.get('cv_avg', '—')}%")
            m3.metric("CV Std Dev",      f"±{model_stats.get('cv_spread','—')}%")
            m4.metric("Training Samples", model_stats.get("n_train","—"))

            # per class F1, precision, recall bar chart
            report = model_stats.get("per_class", {})
            cats   = label_order

            f1_vals   = [round(report.get(c, {}).get("f1-score",  0) * 100, 1) for c in cats]
            prec_vals = [round(report.get(c, {}).get("precision", 0) * 100, 1) for c in cats]
            rec_vals  = [round(report.get(c, {}).get("recall",    0) * 100, 1) for c in cats]

            fig_metrics = go.Figure()
            fig_metrics.add_trace(go.Bar(name="F1 Score",  x=cats, y=f1_vals,   marker_color="#667eea"))
            fig_metrics.add_trace(go.Bar(name="Precision", x=cats, y=prec_vals, marker_color="#48bb78"))
            fig_metrics.add_trace(go.Bar(name="Recall",    x=cats, y=rec_vals,  marker_color="#ed8936"))
            fig_metrics.update_layout(
                barmode="group",
                title="Per-class Metrics (%)",
                yaxis=dict(range=[0, 115]),
                height=340,
                margin=dict(l=30, r=30, t=50, b=30),
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_metrics, use_container_width=True)

            # confusion matrix
            cm_data = model_stats.get("conf_mat")
            if cm_data:
                fig_cm = px.imshow(
                    np.array(cm_data),
                    x=cats, y=cats,
                    color_continuous_scale="Blues",
                    text_auto=True,
                    title="Confusion Matrix — Test Set",
                    labels=dict(x="Predicted", y="Actual"),
                )
                fig_cm.update_layout(height=400, margin=dict(l=30, r=30, t=60, b=30))
                st.plotly_chart(fig_cm, use_container_width=True)

            # data distribution pie
            count_by_label = Counter(lbl for _, lbl in data_samples)
            dist_df = pd.DataFrame({
                "Category": list(count_by_label.keys()),
                "Count":    list(count_by_label.values())
            })
            color_lookup = {
                "Normal": "#28a745", "Stress": "#ffc107",
                "Anxiety": "#fd7e14", "Depression": "#dc3545", "Crisis": "#6f0000"
            }
            fig_pie = px.pie(
                dist_df,
                names="Category", values="Count",
                title="Dataset Distribution",
                color="Category",
                color_discrete_map=color_lookup
            )
            fig_pie.update_layout(height=360, margin=dict(l=30, r=30, t=60, b=30))
            st.plotly_chart(fig_pie, use_container_width=True)

    with tab_user:
        if "last_result" not in st.session_state:
            st.info("Go to **📝 Text Analysis**, enter some text and click Analyse first.")
        else:
            res = st.session_state["last_result"]
            st.markdown(make_result_card(res["label"], res["risk"]), unsafe_allow_html=True)

            left, right = st.columns(2)
            with left:
                st.plotly_chart(make_gauge(res["risk"]), use_container_width=True)
            with right:
                st.plotly_chart(make_bar_chart(res["probs"]), use_container_width=True)

        # radar chart if quiz done
        if "phq_answers" in st.session_state and "gad_answers" in st.session_state:
            st.subheader("Symptom Radar Chart")

            radar_labels = (
                [f"D: {q[:22]}" for q in phq9_qs] +
                [f"A: {q[:22]}" for q in gad7_qs]
            )
            radar_vals = st.session_state["phq_answers"] + st.session_state["gad_answers"]
            radar_vals_closed  = radar_vals + [radar_vals[0]]
            radar_labels_closed = radar_labels + [radar_labels[0]]

            fig_radar = go.Figure(go.Scatterpolar(
                r=radar_vals_closed,
                theta=radar_labels_closed,
                fill="toself",
                line_color="#667eea",
                fillcolor="rgba(102,126,234,0.25)",
                name="Symptoms"
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 3])),
                title="Symptom Intensity",
                height=500,
                margin=dict(l=80, r=80, t=60, b=40)
            )
            st.plotly_chart(fig_radar, use_container_width=True)


# ============================================================
# PAGE 5 — RESOURCES
# ============================================================
elif current_page == "📚 Resources":

    st.title("📚 Resources & Help")
    st.write("You are not alone. Help is always available.")

    st.subheader("India — Crisis Helplines")
    helpline_data = [
        ("iCall — TISS Mumbai",         "9152987821",    "Mon–Sat, 8am–10pm"),
        ("Vandrevala Foundation",       "1860-2662-345", "24 × 7, free"),
        ("NIMHANS Bangalore",           "080-46110007",  "24 × 7"),
        ("Fortis Mental Health",        "8376804102",    "Mon–Sat, 9am–6pm"),
        ("Aasra",                       "9820466627",    "24 × 7"),
        ("Snehi",                       "044-24640050",  "Mon–Sat, 8am–10pm"),
    ]
    st.dataframe(
        pd.DataFrame(helpline_data, columns=["Organisation", "Number", "Hours"]),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Self Help Techniques")
        techniques = {
            "4-7-8 Breathing":          "Inhale 4 seconds, hold 7, exhale 8. Do this 4 times.",
            "5-4-3-2-1 Grounding":      "Name 5 things you see, 4 hear, 3 touch, 2 smell, 1 taste.",
            "Progressive Muscle Relax": "Tense then release each muscle group, starting from toes.",
            "Daily Journalling":        "Write freely for 10 minutes every day to clear your mind.",
            "Box Breathing":            "Inhale 4s, hold 4s, exhale 4s, hold 4s. Repeat.",
            "Daily Walk":               "Even a 20 minute walk can reduce anxiety and low mood.",
        }
        for name, desc in techniques.items():
            with st.expander(f"✅ {name}"):
                st.write(desc)

    with right_col:
        st.subheader("Useful Links")
        useful_links = [
            ("NIMHANS India",           "https://nimhans.ac.in"),
            ("WHO Mental Health",       "https://www.who.int/health-topics/mental-health"),
            ("iCall Helpline",          "https://icallhelpline.org"),
            ("Mental Health Foundation","https://www.mentalhealth.org.uk"),
            ("Headspace App",           "https://www.headspace.com"),
            ("Mind UK",                 "https://www.mind.org.uk"),
        ]
        for name, url in useful_links:
            st.markdown(f"🔗 [{name}]({url})")

    st.markdown("---")
    st.subheader("When should you see a professional?")
    warning_signs = [
        "Symptoms have lasted more than 2 weeks",
        "You are regularly missing work or college because of how you feel",
        "You are using alcohol or substances to cope",
        "You are having thoughts of self harm or suicide",
        "Your sleep, appetite or personal hygiene has changed a lot",
        "People close to you have expressed concern about you",
    ]
    for sign in warning_signs:
        st.warning(f"⚠️ {sign}")

    st.markdown(
        '<div class="note-box">⚠️ <strong>Disclaimer:</strong> This application is for educational '
        'purposes only. PHQ-9 and GAD-7 are screening tools, not diagnostic tests. '
        'Always consult a qualified mental health professional for proper diagnosis and treatment.</div>',
        unsafe_allow_html=True
    )
