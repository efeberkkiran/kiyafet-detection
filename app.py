"""FabricGuard AI: YOLO ile leke tespiti ve piksel tabanlı leke silme.

Açılış sayfası Leke Silme; önceki kusur tespiti sayfası menüde durur.
"""

import subprocess
import sys
from pathlib import Path

from streamlit import runtime

# "python app.py" ile çalıştırılınca uygulamayı Streamlit ile yeniden başlatır.
if __name__ == "__main__" and not runtime.exists():
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())]))

import streamlit as st

sayfa = st.navigation([
    st.Page("sayfalar/leke_silme.py", title="Leke Silme", icon="🧽", default=True),
    st.Page("sayfalar/kusur_tespiti.py", title="Kusur Tespiti", icon="🔍", url_path="kusur_tespiti"),
])
sayfa.run()
