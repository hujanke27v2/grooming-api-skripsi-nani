# ==============================================================================
# MODUL TEXT PREPROCESSING UNTUK API (VS CODE / RAILWAY)
# Diadaptasi dari pipeline Google Colab dataset PAN12 (tanpa Drive & tanpa pandas)
# Tahapan: Data Cleaning -> Case Folding -> Normalization -> Tokenizing ->
#          Stopword Removal -> Lemmatization
# ==============================================================================

import html
import re

import spacy

# ==============================================================================
# 1. MUAT MODEL BAHASA SPACY (SEKALI SAJA SAAT SERVER AKTIF)
# ==============================================================================
# Pastikan model sudah terinstal di environment:
#   python -m spacy download en_core_web_lg
nlp = spacy.load("en_core_web_lg", disable=["parser", "ner"])


# ==============================================================================
# 2. KAMUS & ATURAN PREPROCESSING (IDENTIK DENGAN COLAB)
# ==============================================================================
kamus_normal = {
    # --- Angka usia ---
    '8': 'eight', '9': 'nine', '10': 'ten', '11': 'eleven', '12': 'twelve',
    '13': 'thirteen', '14': 'fourteen', '15': 'fifteen', '16': 'sixteen', '17': 'seventeen',

    # --- Kontraksi ---
    'im': 'i am', 'ive': 'i have', 'id': 'i would', 'ill': 'i will',
    'youre': 'you are', 'youve': 'you have', 'youll': 'you will',
    'hes': 'he is', 'shes': 'she is', 'its': 'it is', 'lets': 'let us',
    'theyre': 'they are', 'theyve': 'they have', 'theyll': 'they will',
    'thats': 'that is', 'whats': 'what is', 'whatts': 'what is',
    'heres': 'here is', 'theres': 'there is',
    'dont': 'do not', 'didnt': 'did not', 'doesnt': 'does not',
    'cant': 'cannot', 'wont': 'will not', 'isnt': 'is not', 'arent': 'are not',
    'wasnt': 'was not', 'werent': 'were not',
    'havent': 'have not', 'hasnt': 'has not', 'hadnt': 'had not',
    'wouldnt': 'would not', 'couldnt': 'could not', 'shouldnt': 'should not',

    # --- Sapaan & persetujuan ---
    'hi': 'hello', 'hai': 'hello', 'halo': 'hello', 'hola': 'hello',
    'hey': 'hello', 'heyy': 'hello', 'helo': 'hello', 'hii': 'hello', 'ello': 'hello',
    'okay': 'ok', 'okie': 'ok', 'okey': 'ok', 'okies': 'ok', 'okays': 'ok',
    'oki': 'ok', 'oke': 'ok', 'okk': 'ok', 'okaay': 'ok',
    'kk': 'ok', 'k': 'ok', 'mkay': 'ok', 'mmkay': 'ok', 'kay': 'ok',
    'yeah': 'yes', 'yeahh': 'yes', 'yep': 'yes', 'yea': 'yes', 'yup': 'yes', 'yupp': 'yes',
    'noo': 'no', 'ditto': 'same',

    # --- Singkatan & slang chat ---
    'u': 'you', 'ur': 'your', 'urs': 'yours', 'yur': 'your', 'urself': 'yourself', 'r': 'are',
    'hbu': 'how about you', 'fyi': 'for your information', 'ic': 'i see',
    'idk': 'i do not know', 'dunno': 'do not know', 'np': 'no problem', 'jk': 'just kidding',
    'omg': 'oh my god', 'srry': 'sorry', 'plz': 'please', 'pls': 'please',
    'thx': 'thanks', 'thxs': 'thank you', 'ty': 'thank you',
    'coz': 'because', 'cuz': 'because', 'cos': 'because',
    'wanna': 'want to', 'gonna': 'going to', 'gona': 'going to', 'gotta': 'got to',
    'wat': 'what', 'prob': 'problem', 'fav': 'favourite', 'nite': 'night',
    'hr': 'hour', 'hrs': 'hours', 'buzz': 'call', 'pic': 'picture', 'pci': 'picture',
    'cam': 'camera', 'asl': 'age sex location',
    'bf': 'boyfriend', 'gf': 'girlfriend', 'f': 'female', 'm': 'male', 'bi': 'bisexual',

    # --- Perbaikan typo & penyeragaman kata kunci ---
    'gril': 'girl', 'childern': 'children', 'pedo': 'pedophile', 'paedo': 'pedophile',
    'bitc': 'bitch', 'fag': 'faggot', 'ttitty': 'titty', 'pusyy': 'pussy',
    'penetate': 'penetrate', 'masterbate': 'masturbate',
    'alredy': 'already', 'allready': 'already', 'alrdy': 'already', 'alreadi': 'already',
    'wuld': 'would', 'particualr': 'particular', 'using': 'use',
    'knwo': 'know', 'kno': 'know', 'knoo': 'know', 'meen': 'mean', 'writtne': 'written',
    'workin': 'working', 'chattin': 'chatting', 'chilln': 'chilling',
    'wnated': 'wanted', 'courios': 'curious', 'differnt': 'different',
    'downl,oads': 'download',
}

stopword_tambahan = {
    'etc', 'yuppie', 'hehe', 'lmao', 'lol', 'wer', 'btw', 'ahahaa', 'ahaha',
    'haha', 'er', 'hihi', 'href', 'eh', 'ofa', 'acrossh', 'thatts', 'ofcourse',
    'lbest', 'gbest', 'sqrt', 'sum', 'min', 'max', 'sorta', 'kinda', 'buh',
    'for', 'if', 'else', 'end', 'wi', 'wf', 'eit', 'fit', 'ima', 'cantt',
    'ecaa', 'fb', 'ab', 'dce', 'cf', 'bbl', 'brb', 'ccos', 'tastic', 'bout',
    'ff', 'de', 'bffbcaf', 'eaf', 'dff', 'cbd', 'llol', 'poppin', 'doin',
    'fbf', 'ia', 'dfe', 'fac', 'echoed', 'yay', 'nm', 'nvm', 'gasp', 'lawl',
    'whoops', 'xd', 'ya', 'echo', 'span', 'class', 'gensmall', 'sh', 'whatcha',
    'isn', 'aren', 'wasn', 'weren', 'artb', 'jkafd', 'aljfaljf', 'ajdl',
    'haven', 'hasn', 'hadn', 'doesn', 'whoa', 'hahaha', 'kidn', 'ohkk',
    'don', 'didn', 'won', 'wouldn', 'couldn', 'shouldn', 'ffs', 'wats',
    've', 'll', 're', 'apos', 'soo', 'wtz', 'frm', 'wher', 'hah',
}

kata_dikecualikan_stopword = {
    'call', 'thing', 'use', 'masturbating', 'naked',
    'alone', 'anyone', 'nobody', 'nothing', 'own',
    'between', 'behind', 'without', 'else', 'never',
    'show', 'keep', 'see', 'take', 'put', 'give', 'say',
    'name', 'where', 'now',
    'eight', 'nine', 'ten', 'eleven', 'twelve', 'fifteen',
}

kata_dikecualikan_ulang = {'naked', 'slave'}

koreksi_lemma = {
    'naked': 'naked',
    'bored': 'bored',
    'boring': 'boring',
    'pants': 'pants',
    'amazing': 'amazing',
    'smoking': 'smoke',
}

VOKAL = set("aeiouy")


# ==============================================================================
# 3. FUNGSI VALIDASI TOKEN & LEMMATIZATION
# ==============================================================================
def adalah_token_valid(t: str) -> bool:
    if t.isdigit():
        return len(t) <= 4
    if re.fullmatch(r'[a-z]\d+', t):
        return False
    if re.fullmatch(r'\d+[a-z]+', t):
        return False
    if len(t) > 16:
        return False
    if len(t) >= 7:
        if not any(ch in VOKAL for ch in t):
            return False
        if re.search(r'[^aeiouy]{5,}', t):
            return False
        if len(t) >= 10 and t not in kata_dikecualikan_stopword and nlp.vocab[t].is_oov:
            return False
    return True


def terapkan_fallback(kata: str) -> str:
    if kata.endswith('ing') and len(kata) > 5:
        akar = kata[:-3]
        if not nlp.vocab[akar].is_oov and len(akar) >= 3:
            return akar
        if len(akar) >= 3 and akar[-1] == akar[-2] and not nlp.vocab[akar[:-1]].is_oov:
            return akar[:-1]

    elif kata.endswith('ed') and len(kata) > 4:
        akar = kata[:-2]
        if not nlp.vocab[akar + 'e'].is_oov and len(akar + 'e') >= 4:
            return akar + 'e'
        if not nlp.vocab[akar].is_oov and len(akar) >= 3:
            return akar
        if len(akar) >= 3 and akar[-1] == akar[-2] and not nlp.vocab[akar[:-1]].is_oov:
            return akar[:-1]

    return kata


def bangun_lemma_map(kata_unik: set[str], batch_size: int = 2000) -> dict[str, str]:
    kata_list = [k for k in kata_unik if not k.isdigit()]
    lemma_map = {k: k for k in kata_unik if k.isdigit()}

    for kata, doc in zip(kata_list, nlp.pipe(kata_list, batch_size=batch_size)):
        if kata in koreksi_lemma:
            lemma_map[kata] = koreksi_lemma[kata]
            continue

        hasil = kata
        if len(doc) > 0:
            lemma = doc[0].lemma_.lower().strip()
            if lemma and lemma != '-pron-' and lemma != kata:
                lemma_map[kata] = koreksi_lemma.get(lemma, lemma)
                continue
            if lemma and lemma != '-pron-':
                hasil = lemma

        hasil_akhir = terapkan_fallback(hasil)
        lemma_map[kata] = koreksi_lemma.get(hasil_akhir, hasil_akhir)

    return lemma_map


# ==============================================================================
# 4. PIPELINE PREPROCESSING UNTUK 1 TEKS INPUT (DIPANGGIL OLEH app.py)
# ==============================================================================
def prep_sampai_stopword(teks: str) -> list[str]:
    if teks is None or not str(teks).strip():
        return []

    # Tahap 1: Data Cleaning
    teks = html.unescape(str(teks))
    teks = re.sub(r'http\S+|www\S+', ' ', teks)
    teks = re.sub(r"['’]", "", teks)
    teks = re.sub(r'[^a-zA-Z0-9\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()

    # Tahap 2: Case Folding
    teks = teks.lower()

    # Tahap 3 & 4: Normalization & Tokenizing
    tokens_norm = []
    for token in teks.split():
        if token in kata_dikecualikan_ulang:
            token_pendek = token
        else:
            token_pendek = re.sub(r'(.)\1{2,}', r'\1', token)

        hasil_norm = kamus_normal.get(token_pendek, token_pendek)
        tokens_norm.extend(hasil_norm.split())

    # Tahap 5: Stopword Removal & Penyaringan Token Tidak Valid
    tokens_clean = [
        t for t in tokens_norm
        if (len(t) > 1 or t.isdigit())
        and (t in kata_dikecualikan_stopword or not nlp.vocab[t].is_stop)
        and t not in stopword_tambahan
        and adalah_token_valid(t)
    ]
    return tokens_clean


def preprocess_satu_teks(teks: str) -> str:
    """
    Membersihkan satu teks pesan masuk dan mengembalikan string teks_final
    dengan alur lemmatization yang identik dengan tahap training di Colab.
    """
    tokens = prep_sampai_stopword(teks)
    if not tokens:
        return ""

    lemma_map = bangun_lemma_map(set(tokens))
    return " ".join(lemma_map.get(t, t) for t in tokens)


# Tes cepat langsung dari terminal VS Code: python preprocessing.py
if __name__ == "__main__":
    contoh = "Heyyy!! im 14, wanna send me ur pic? haha http://example.com"
    print("Asli  :", contoh)
    print("Bersih:", preprocess_satu_teks(contoh))