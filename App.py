import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import hashlib
from groq import Groq
from google import genai
from google.genai import types

st.set_page_config(page_title="IA de Estudos da Escola", page_icon="📚", layout="wide")

@st.cache_resource
def carregar_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = carregar_embedder()

@st.cache_resource
def obter_banco_compartilhado():
    return {
        "index": None,
        "trechos": [],
        "arquivos": {}
    }

banco = obter_banco_compartilhado()

groq_key = st.secrets.get("GROQ_API_KEY", "")
gemini_key = st.secrets.get("GEMINI_API_KEY", "")

cliente_groq = Groq(api_key=groq_key) if groq_key else None
cliente_gemini = genai.Client(api_key=gemini_key) if gemini_key else None

def dividir_texto(texto, tamanho=900, sobreposicao=150):
    trechos = []
    i = 0
    while i < len(texto):
        trecho = texto[i:i+tamanho].strip()
        if len(trecho) > 30:
            trechos.append(trecho)
        i += (tamanho - sobreposicao)
    return trechos

def processar_arquivos(arquivos_enviados):
    mensagens = []
    for arq in arquivos_enviados:
        bytes_arq = arq.getvalue()
        hash_arq = hashlib.md5(bytes_arq).hexdigest()
        
        if hash_arq in banco["arquivos"]:
            mensagens.append(f"ℹ️ **{arq.name}** já está na base de estudos.")
            continue
        
        texto_total = ""
        nome_lower = arq.name.lower()
        
        try:
            if nome_lower.endswith(".txt"):
                texto_total = bytes_arq.decode("utf-8", errors="ignore")
            elif nome_lower.endswith(".pdf"):
                leitor = PdfReader(arq)
                for pag in leitor.pages:
                    t = pag.extract_text()
                    if t:
                        texto_total += t + "\n"
            
            texto_total = " ".join(texto_total.split())
            if not texto_total:
                mensagens.append(f"⚠️ **{arq.name}** está vazio ou é uma imagem sem texto.")
                continue
                
            novos_trechos = dividir_texto(texto_total)
            metadados = [{"texto": t, "arquivo": arq.name} for t in novos_trechos]
            
            vetores = embedder.encode([m["texto"] for m in metadados], normalize_embeddings=True)
            vetores = np.ascontiguousarray(np.array(vetores, dtype="float32"))
            
            if banco["index"] is None:
                banco["index"] = faiss.IndexFlatIP(vetores.shape[1])
            
            banco["index"].add(vetores)
            banco["trechos"].extend(metadados)
            banco["arquivos"][hash_arq] = arq.name
            mensagens.append(f"✅ **{arq.name}** adicionado ({len(novos_trechos)} trechos)!")
            
        except Exception as e:
            mensagens.append(f"❌ Erro ao ler **{arq.name}**: {e}")
            
    return mensagens

def consultar_ia(prompt_sistema, prompt_usuario):
    if cliente_groq:
        try:
            resposta = cliente_groq.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": prompt_sistema},
                    {"role": "user", "content": prompt_usuario}
                ],
                temperature=0.5,
                max_tokens=1500
            )
            return resposta.choices[0].message.content
        except Exception as e:
            print(f"Groq falhou, tentando Gemini: {e}")

    if cliente_gemini:
        try:
            resposta = cliente_gemini.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt_usuario,
                config=types.GenerateContentConfig(
                    system_instruction=prompt_sistema,
                    temperature=0.5
                )
            )
            return resposta.text
        except Exception as e:
            return f"❌ As duas APIs atingiram o limite momentâneo. Tente novamente em 1 minuto. ({e})"

    return "⚠️ Nenhuma chave de API configurada nos Secrets do Streamlit."

st.title("📚 IA de Estudos da Escola")
st.caption("Suba apostilas (PDF ou TXT) ou tire dúvidas diretamente no chat abaixo.")

with st.sidebar:
    st.header("📂 Materiais da Turma")
    arquivos = st.file_uploader(
        "Adicionar PDF ou TXT", 
        type=["pdf", "txt"], 
        accept_multiple_files=True
    )
    if arquivos:
        if st.button("📥 Salvar na Base de Estudos", use_container_width=True):
            with st.spinner("Lendo materiais..."):
                avisos = processar_arquivos(arquivos)
                for av in avisos:
                    st.info(av)

    st.write(f"**Arquivos na base:** {len(banco['arquivos'])} | **Trechos:** {len(banco['trechos'])}")
    if banco["arquivos"]:
        with st.expander("Ver arquivos carregados"):
            for nome in banco["arquivos"].values():
                st.write(f"- {nome}")

    st.divider()
    modo = st.radio(
        "🎯 O que você quer fazer?",
        [
            "💬 Tirar dúvida",
            "📝 Miniprova com gabarito",
            "🎓 Explicação simples",
            "🧠 Macetes para decorar"
        ]
    )

if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if pergunta := st.chat_input("Digite sua dúvida ou o tema da miniprova..."):
    st.session_state.mensagens.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    contexto = ""
    fontes = set()
    if banco["index"] is not None and banco["index"].ntotal > 0:
        q_vec = embedder.encode([pergunta], normalize_embeddings=True)
        q_vec = np.ascontiguousarray(np.array(q_vec, dtype="float32"))
        k = min(5, banco["index"].ntotal)
        _, indices = banco["index"].search(q_vec, k)
        trechos_achados = []
        for idx in indices[0]:
            if 0 <= idx < len(banco["trechos"]):
                item = banco["trechos"][idx]
                trechos_achados.append(f"[{item['arquivo']}]: {item['texto']}")
                fontes.add(item["arquivo"])
        contexto = "\n\n".join(trechos_achados)

    instrucoes_modo = {
        "💬 Tirar dúvida": "Responda à dúvida do aluno de forma clara, objetiva e didática.",
        "📝 Miniprova com gabarito": "Crie uma miniprova de 5 questões de múltipla escolha (A, B, C, D) sobre o pedido. Coloque o GABARITO COMENTADO apenas no final.",
        "🎓 Explicação simples": "Explique o assunto como um professor paciente, usando exemplos fáceis do dia a dia e um resumo final.",
        "🧠 Macetes para decorar": "Crie frases mnemônicas, siglas, rimas ou associações fáceis para o aluno memorizar o conteúdo."
    }

    prompt_sistema = (
        "Você é um tutor escolar brasileiro muito didático. Responda sempre em português do Brasil. "
        "Se houver MATERIAL DE ESTUDO abaixo, baseie sua resposta nele. Se não houver material, "
        "responda usando seu conhecimento escolar normalmente."
    )

    prompt_final = f"""
MATERIAL DE ESTUDO DISPONÍVEL:
{contexto if contexto else "Nenhum arquivo enviado ainda."}

MODO ESCOLHIDO PELO ALUNO: {instrucoes_modo[modo]}
PERGUNTA DO ALUNO: {pergunta}
(Siga estritamente o modo escolhido acima ao responder).
"""

    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            resposta_ia = consultar_ia(prompt_sistema, prompt_final)
            if fontes:
                resposta_ia += f"\n\n---\n📎 **Fontes consultadas:** {', '.join(fontes)}"
            st.markdown(resposta_ia)
            st.session_state.mensagens.append({"role": "assistant", "content": resposta_ia})

