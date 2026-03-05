#%% devis_generator.py
from fpdf import FPDF
import datetime

class DevisGenerator:
    def __init__(self):
        self.pdf = FPDF()
        self.pdf.add_page()
        self.pdf.set_font("Arial", size=12)

    def header(self):
        self.pdf.set_font("Arial", 'B', 16)
        self.pdf.cell(0, 10, "OPTiQUANT IA - Devis", ln=1, align='C')
        self.pdf.set_font("Arial", size=10)
        self.pdf.cell(0, 10, f"Paris / Guadeloupe – {datetime.date.today()}", ln=1, align='C')
        self.pdf.ln(10)

    def client_info(self, client_name, client_email, project):
        self.pdf.set_font("Arial", 'B', 12)
        self.pdf.cell(0, 10, "Client :", ln=1)
        self.pdf.set_font("Arial", size=11)
        self.pdf.multi_cell(0, 8, f"{client_name}\n{client_email}\nProjet : {project}")
        self.pdf.ln(10)

    def items(self, items_list):
        self.pdf.set_font("Arial", 'B', 12)
        self.pdf.cell(90, 10, "Description", border=1)
        self.pdf.cell(30, 10, "Qté", border=1)
        self.pdf.cell(40, 10, "Prix HT €", border=1)
        self.pdf.cell(30, 10, "Total HT €", border=1, ln=1)

        self.pdf.set_font("Arial", size=11)
        total_ht = 0
        for desc, qty, price in items_list:
            subtotal = qty * price
            total_ht += subtotal
            self.pdf.cell(90, 8, desc, border=1)
            self.pdf.cell(30, 8, str(qty), border=1, align='C')
            self.pdf.cell(40, 8, f"{price:.2f}", border=1, align='R')
            self.pdf.cell(30, 8, f"{subtotal:.2f}", border=1, align='R', ln=1)

        self.pdf.ln(5)
        self.pdf.set_font("Arial", 'B', 12)
        self.pdf.cell(160, 10, "Total HT :", align='R')
        self.pdf.cell(30, 10, f"{total_ht:.2f} €", align='R', ln=1)
        self.pdf.cell(160, 10, "TVA 20% :", align='R')
        self.pdf.cell(30, 10, f"{total_ht*0.2:.2f} €", align='R', ln=1)
        self.pdf.set_font("Arial", 'B', 14)
        self.pdf.cell(160, 12, "Total TTC :", align='R')
        self.pdf.cell(30, 12, f"{total_ht*1.2:.2f} €", align='R')

    def save(self, filename="devis.pdf"):
        self.pdf.output(filename)

# Exemple d'utilisation
devis = DevisGenerator()
devis.header()
devis.client_info("Société XYZ", "contact@xyz.com", "Développement bot trading Solana")
devis.items([
    ("Conception et développement bot trading Solana", 1, 1800),
    ("Intégration IA / backtesting", 1, 1200),
    ("Dashboard Streamlit + déploiement", 1, 800),
])
devis.save("devis_client_xyz.pdf")
print("Devis généré : devis_client_xyz.pdf")
# %%
import pandas as pd

trades_path = r"C:\Users\Labry\Documents\UPWORK_STRATS\PROJETS\UPWORK_PROJET_3\backtester\crypto\trades.csv"
df_trades = pd.read_csv(trades_path)   

print(df_trades[df_trades["asset"] == "BTC/USDT"].head())
# %%
