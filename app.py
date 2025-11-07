from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os
import sqlite3
import requests
from twilio.rest import Client
from apscheduler.schedulers.background import BackgroundScheduler
from werkzeug.security import generate_password_hash, check_password_hash
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from io import BytesIO

app = Flask(__name__)
app.secret_key = "supersecretkey"

# -------------------------------
# Twilio Setup
# -------------------------------
from dotenv import load_dotenv

load_dotenv()  # Load variables from .env

TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_NUMBER = os.getenv("TWILIO_NUMBER")
twilio_client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
# OW_API_KEY = os.getenv("OW_API_KEY")



# -------------------------------
# SQLite DB for users (alert subscription)
# -------------------------------
def init_user_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            phone TEXT,
            soil TEXT,
            crop TEXT,
            district TEXT,
            last_alert TEXT
        )
    ''')
    conn.commit()
    conn.close()
init_user_db()

def store_user(name, phone, soil, crop, district):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute('''INSERT INTO users (name, phone, soil, crop, district)
                 VALUES (?, ?, ?, ?, ?)''', (name, phone, soil, crop, district))
    conn.commit()
    conn.close()

# -------------------------------
# SQLite DB for authentication
# -------------------------------
def init_auth_db():
    conn = sqlite3.connect("users_auth.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS auth_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()
init_auth_db()

# -------------------------------
# OpenWeather setup
# -------------------------------
OW_API_KEY = "0d87b8a08ca092166b9c481b454edfa5"

def check_weather(city):
    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {"q": city, "appid": OW_API_KEY, "units": "metric"}
        res = requests.get(url, params=params, timeout=8).json()
    except Exception as e:
        return False, "Unable to fetch weather now."

    if "main" not in res or "weather" not in res:
        return False, "Unable to fetch weather now."

    temp = res['main']['temp']
    desc = res['weather'][0]['main'].lower()
    if 'rain' in desc or temp < 20:
        return True, f"Weather Alert! {desc.capitalize()}, Temp: {temp}°C"
    return False, f"Weather is fine: {desc.capitalize()}, Temp: {temp}°C"

# -------------------------------
# Send SMS
# -------------------------------
def send_sms(phone, message):
    try:
        msg = twilio_client.messages.create(body=message, from_=TWILIO_NUMBER, to=phone)
        print(f"✅ SMS sent to {phone} | SID: {msg.sid}")
    except Exception as e:
        print(f"❌ Failed to send SMS to {phone}: {e}")

# -------------------------------
# Send Alerts (scan users db)
# -------------------------------
def send_alerts():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT id, name, phone, crop, district FROM users")
    users = c.fetchall()
    for uid, name, phone, crop, district in users:
        alert, msg = check_weather(district)
        if alert:
            sms_message = f"Hi {name}, your {crop} crop in {district} may be affected.\n{msg}"
            send_sms(phone, sms_message)
            c.execute("UPDATE users SET last_alert=? WHERE id=?",
                      (pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), uid))
            print(f"Alert sent to {name} ({phone})")
        else:
            print(f"No alert for {name} ({phone}) – Weather is fine")
    conn.commit()
    conn.close()

# -------------------------------
# Scheduler (6-hour alerts)
# -------------------------------
scheduler = BackgroundScheduler()
scheduler.add_job(func=send_alerts, trigger="interval", hours=6)
scheduler.start()

# -------------------------------
# Load CSV Helper
# -------------------------------
def load_csv(path, rename_cols=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.upper().str.replace(" ", "_")
    if rename_cols:
        df.rename(columns=rename_cols, inplace=True)
    return df

# -------------------------------
# Load Datasets
# -------------------------------
yield_df = load_csv("Tamilnadu agriculture yield data.csv")
rainfall_df = load_csv("rainfall.csv", rename_cols={"AREA":"DISTRICT","YEAR":"CROP_YEAR","AVERAGE_RAIN_FALL_MM_PER_YEAR":"RAINFALL"})
pesticide_df = load_csv("pesticides.csv", rename_cols={"AREA":"DISTRICT","YEAR":"CROP_YEAR","VALUE":"PESTICIDE_USE"})
cropdata_df = load_csv("crop_data.csv")
crop_recommend_df = load_csv("crop_recommend_100.csv")

# Merge datasets safely
df = yield_df.copy()
if "DISTRICT" in df.columns and "DISTRICT" in rainfall_df.columns:
    merge_cols = ["DISTRICT"]
    if "CROP_YEAR" in df.columns and "CROP_YEAR" in rainfall_df.columns:
        merge_cols.append("CROP_YEAR")
    df = df.merge(rainfall_df[merge_cols + ["RAINFALL"]], on=merge_cols, how="left")
if "DISTRICT" in df.columns and "DISTRICT" in pesticide_df.columns:
    merge_cols = ["DISTRICT"]
    if "CROP_YEAR" in df.columns and "CROP_YEAR" in pesticide_df.columns:
        merge_cols.append("CROP_YEAR")
    df = df.merge(pesticide_df[merge_cols + ["PESTICIDE_USE"]], on=merge_cols, how="left")
df = df.merge(cropdata_df, on="CROP", how="left")
df["SEASON"] = df.get("SEASON", "UNKNOWN").fillna("Unknown")
districts_list = df.get("DISTRICT_NAME", df.get("DISTRICT")).dropna().unique()
soil_types = ["Alluvial","Black","Red","Laterite","Clay","Sandy"]

# -------------------------------
# Routes
# -------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", districts=districts_list, soil_types=soil_types)

# -------------------------------
# Prediction Route
# -------------------------------
# -------------------------------
# Prediction Route
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    crop_input = request.form.get("crop", "").strip()
    district_selected = request.form.get("district", "")
    soil_selected = request.form.get("soil", "")
    hectares = float(request.form.get("hectare", 1))  # Get user input for area

    # Filter dataset for selected crop & district
    data = df[(df["CROP"].str.lower() == crop_input.lower()) &
              ((df.get("DISTRICT_NAME", df.get("DISTRICT"))) == district_selected)]
    data = data.dropna(subset=["PRODUCTION"])

    if data.empty:
        return render_template(
            "result.html",
            crop=crop_input,
            district=district_selected,
            soil=soil_selected,
            prediction="N/A",
            sowing="Not Available",
            plot_url=None,
            alert_message="⚠️ No data found for this crop and district.",
            accuracy="N/A",
            recommendations=[]
        )

    # Select features for model
    features = ["CROP_YEAR", "RAINFALL", "PESTICIDE_USE", "N", "P", "K", "PH", "SOIL_RAINFALL", "TEMP"]
    features = [f for f in features if f in data.columns]

    if "CROP_YEAR" not in features:
        data = data.reset_index()
        data["INDEX_FEATURE"] = data.index
        features.append("INDEX_FEATURE")

    X = data[features].fillna(0)
    y = data["PRODUCTION"]

    # Train Linear Regression
    model = LinearRegression()
    model.fit(X, y)

    # Predict next year's production per hectare
    time_col = "CROP_YEAR" if "CROP_YEAR" in X.columns else "INDEX_FEATURE"
    next_time = int(X[time_col].max() + 1)
    future_input = pd.DataFrame({col: [X[col].mean()] if col != time_col else [next_time] for col in features})
    pred_production_per_ha = model.predict(future_input)[0]

    # Multiply by user hectares for total predicted yield
    total_yield = pred_production_per_ha * hectares
    prediction_text = f"{total_yield:.2f} tonnes"  # Display total yield

    # Model accuracy
    try:
        accuracy_text = f"{round(r2_score(y, model.predict(X)) * 100, 2)} %"
    except Exception:
        accuracy_text = "N/A"

    # Sowing season
    season_months = {
        "Kharif": "June - September",
        "Rabi": "October - February",
        "Zaid": "March - May",
        "Whole Year": "Any month",
        "Autumn": "September - October",
        "Summer": "March - June",
        "Winter": "November - January",
        "Unknown": "Not Available"
    }
    sowing_text = data["SEASON"].mode()[0] if "SEASON" in data.columns else "Unknown"
    sowing_month = season_months.get(sowing_text, "Not Available")

    # Recommendations
    recommendations = []
    rec_row = crop_recommend_df[crop_recommend_df["CROP"].str.lower() == crop_input.lower()]
    if not rec_row.empty:
        row = rec_row.iloc[0]
        recommendations.append(f"✅ Suitable soils: {row.get('SUITABLE_SOILS', '')}")
        recommendations.append(f"🌱 N-P-K requirement: {row.get('N_(KG/HA)', '')}-{row.get('P_(KG/HA)', '')}-{row.get('K_(KG/HA)', '')} kg/ha")
        recommendations.append(f"⚖️ pH range: {row.get('MIN_PH', '')} - {row.get('MAX_PH', '')}")
        recommendations.append(f"🌡️ Optimal temperature: {row.get('OPT_TEMPERATURE(°C)', '')} °C")
        recommendations.append(f"💧 Optimal rainfall: {row.get('OPT_RAINFALL(MM)', '')} mm")
        recommendations.append(f"🗓️ Best sowing month: {sowing_month}")

    # Plot historical production
    x_plot = data["CROP_YEAR"] if "CROP_YEAR" in data.columns else data["INDEX_FEATURE"]
    plt.figure(figsize=(6, 4))
    plt.plot(x_plot, y, marker="o", label="Historical Production per ha")
    plt.axhline(pred_production_per_ha, color="red", linestyle="--", label="Predicted per ha")
    plt.xlabel("Year" if "CROP_YEAR" in data.columns else "Index")
    plt.ylabel("Production (tonnes/ha)")
    plt.title(f"{crop_input} Production Prediction - {district_selected}")
    plt.legend()

    img = io.BytesIO()
    plt.savefig(img, format="png", bbox_inches="tight")
    img.seek(0)
    graph_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return render_template(
        "result.html",
        crop=crop_input,
        district=district_selected,
        soil=soil_selected,
        prediction=prediction_text,
        sowing=f"{sowing_text} ({sowing_month})",
        plot_url=graph_url,
        alert_message=None,
        accuracy=accuracy_text,
        recommendations=recommendations
    )




# -------------------------------
# Authentication Routes
# -------------------------------
@app.route("/login_or_register", methods=["GET","POST"])
def login_or_register():
    if request.method=="POST":
        action = request.form.get("action")
        if action == "login":
            return redirect(url_for("login_user"))
        elif action == "register":
            return redirect(url_for("register_user"))
    return render_template("login_or_register.html")

@app.route("/register_user", methods=["GET","POST"])
def register_user():
    next_page = request.args.get("next") or url_for("register_alert")
    if request.method=="POST":
        name = request.form.get("name","").strip()
        email = request.form.get("email","").strip()
        password = generate_password_hash(request.form.get("password","").strip())
        conn = sqlite3.connect("users_auth.db")
        c = conn.cursor()
        try:
            c.execute("INSERT INTO auth_users (name,email,password) VALUES (?,?,?)",(name,email,password))
            conn.commit()
            session["user_id"] = c.lastrowid
            session["user_name"] = name
            flash("Registration successful!", "success")
            return redirect(next_page)
        except sqlite3.IntegrityError:
            flash("Email already registered.", "danger")
        finally:
            conn.close()
    return render_template("register_user.html", next_page=next_page)

@app.route("/login_user", methods=["GET","POST"])
def login_user():
    next_page = request.args.get("next") or url_for("register_alert")
    if request.method=="POST":
        email = request.form.get("email","").strip()
        password = request.form.get("password","").strip()
        conn = sqlite3.connect("users_auth.db")
        c = conn.cursor()
        c.execute("SELECT id, name, password FROM auth_users WHERE email=?",(email,))
        user = c.fetchone()
        conn.close()
        if user and check_password_hash(user[2], password):
            session["user_id"] = user[0]
            session["user_name"] = user[1]
            flash("Login successful!", "success")
            return redirect(next_page)
        else:
            flash("Invalid email or password", "danger")
    return render_template("login_user.html", next_page=next_page)

@app.route("/logout")
def logout_user():
    session.clear()
    flash("Logged out successfully.", "info")
    return redirect(url_for("login_user"))

# -------------------------------
# Alert Registration (immediate + scheduled)
# -------------------------------
@app.route("/register_alert", methods=["GET","POST"])
def register_alert():
    # If you want this page to require login, uncomment the block below:
    # if "user_id" not in session:
    #     return redirect(url_for("login_user", next=url_for("register_alert")))
    if request.method=="POST":
        # If logged-in user exists, prefer session name; otherwise use posted name
        name = session.get("user_name") or request.form.get("name","").strip()
        phone = request.form.get("phone","").strip()
        crop = request.form.get("crop","").strip()
        district = request.form.get("district","")
        soil = request.form.get("soil","")

        # Normalize phone: if missing country code assume +91
        if phone and not phone.startswith("+"):
            phone = "+91" + phone

        store_user(name, phone, soil, crop, district)

        # Immediately send an info SMS (non-blocking)
        alert, msg = check_weather(district)
        if alert:
            sms_message = f"Hi {name}, your {crop} crop in {district} may be affected.\n{msg}"
        else:
            sms_message = f"Hi {name}, no current weather alerts for your {crop} crop in {district}.\n{msg}"
        # best-effort SMS (silent failure is printed in console)
        send_sms(phone, sms_message)

        flash("✅ Your details are stored successfully! You’ll receive SMS alerts.", "success")
        return render_template("register_alert.html", districts=districts_list, soil_types=soil_types)

    return render_template("register_alert.html", districts=districts_list, soil_types=soil_types)

# -------------------------------
# Admin view registered users
# -------------------------------
@app.route("/admin/view/users")
def admin_view_registered_users():
    if "user_id" not in session:
        flash("Please login to access the admin dashboard.", "warning")
        return redirect(url_for("login_user", next=url_for("admin_view_registered_users")))
    conn = sqlite3.connect("users_auth.db")
    c = conn.cursor()
    c.execute("SELECT id, name, email FROM auth_users")
    registered_users = c.fetchall()
    conn.close()
    return render_template("admin_view_users.html", registered_users=registered_users)

# -------------------------------
# Manual Test SMS Route
# -------------------------------
@app.route("/test_sms")
def test_sms():
    test_number = "+919342860772"  # Verified/test number (change as needed)
    send_sms(test_number, "🌾 Test Alert: Weather Alert System is working!")
    return "Test SMS sent! Check your phone."

# -------------------------------
# PDF Download Route
# -------------------------------
@app.route("/download_pdf", methods=["POST"])
def download_pdf():
    crop = request.form.get("crop")
    district = request.form.get("district")
    soil = request.form.get("soil")
    prediction = request.form.get("prediction")
    sowing = request.form.get("sowing")
    accuracy = request.form.get("accuracy")
    recommendations = request.form.getlist("recommendations")

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.setTitle("Crop Yield Prediction Report")

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(180, 760, "Crop Yield Prediction Report")

    pdf.setFont("Helvetica", 12)
    y = 720
    pdf.drawString(50, y, f"Crop: {crop}")
    pdf.drawString(50, y-20, f"District: {district}")
    pdf.drawString(50, y-40, f"Soil Type: {soil}")
    pdf.drawString(50, y-60, f"Predicted Production: {prediction} tonnes")
    pdf.drawString(50, y-80, f"Season: {sowing}")
    pdf.drawString(50, y-100, f"Model Accuracy: {accuracy}")

    y -= 140
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Recommendations:")
    pdf.setFont("Helvetica", 12)
    y -= 20
    for rec in recommendations:
        pdf.drawString(60, y, f"- {rec}")
        y -= 20
        if y < 50:
            pdf.showPage()
            y = 750
            pdf.setFont("Helvetica", 12)

    pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="Crop_Yield_Report.pdf", mimetype="application/pdf")
# -------------------------------
# User Dashboard Route
# -------------------------------
@app.route("/users/view")
def users_view():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT name, phone, soil, crop, district, last_alert FROM users")
    users = c.fetchall()
    conn.close()
    return render_template("users_view.html", users=users)
@app.route('/delete_user/<phone>', methods=['POST'])
def delete_user(phone):
    try:
        conn = sqlite3.connect("users.db")
        c = conn.cursor()
        c.execute("DELETE FROM users WHERE phone=?", (phone,))
        conn.commit()
        conn.close()
        flash('User deleted successfully!', 'success')
    except Exception as e:
        flash(f'Error deleting user: {e}', 'danger')
    return redirect(url_for('users_view'))

# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
