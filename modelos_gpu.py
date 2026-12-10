"""Classificadores CUDA com a interface esperada pelo stacking do scikit-learn."""

import cudf
import cupy as cp
import numpy as np
import torch
from cuml.feature_extraction.text import CountVectorizer, TfidfTransformer
from cuml.linear_model import LogisticRegression
from cuml.naive_bayes import ComplementNB
from cupyx.scipy.sparse import vstack
from sklearn.base import BaseEstimator, ClassifierMixin


def verificar_gpu():
    if cp.cuda.runtime.getDeviceCount() == 0 or not torch.cuda.is_available():
        raise RuntimeError("CUDA precisa estar acessível ao CuPy e ao PyTorch.")
    return torch.cuda.get_device_name(0)


def lotes_textuais(votos, limite=4_000_000):
    votos = np.asarray(votos)
    inicio = 0
    caracteres = 0
    for i, voto in enumerate(votos):
        if caracteres and caracteres + len(voto) > limite:
            yield cudf.Series(votos[inicio:i])
            inicio = i
            caracteres = 0
        caracteres += len(voto)
    if inicio < len(votos):
        yield cudf.Series(votos[inicio:])


class TfidfGPU:
    """Aprende um vocabulário global sem materializar todos os n-gramas de uma vez.

    min_df e max_df seguem o TfidfVectorizer do scikit-learn: int conta votos e
    float é a proporção dos votos. Eles são aplicados à base inteira, e não a cada
    lote, por isso não são repassados ao CountVectorizer.
    """

    def __init__(self, max_features, min_df=1, max_df=1.0, sublinear_tf=False, **opcoes):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.opcoes = opcoes

    def fit_transform(self, votos):
        frequencias = None
        for lote in lotes_textuais(votos):
            contador = CountVectorizer(**self.opcoes)
            try:
                contagens = contador.fit_transform(lote)
            except ValueError as erro:
                if str(erro).startswith("empty vocabulary"):
                    continue
                raise
            presencas = contagens.copy()
            presencas.data = cp.ones_like(presencas.data)
            frequencia_lote = cudf.DataFrame({
                "termo": contador.vocabulary_,
                "frequencia": cp.asarray(contagens.sum(axis=0)).ravel().astype(cp.int64),
                "documentos": cp.asarray(presencas.sum(axis=0)).ravel().astype(cp.int64),
            })
            if frequencias is None:
                frequencias = frequencia_lote
            else:
                frequencias = (cudf.concat([frequencias, frequencia_lote], ignore_index=True)
                               .groupby("termo", as_index=False).sum())
        if frequencias is None:
            raise ValueError("Nenhum termo foi encontrado nos votos de treino.")
        total = len(votos)
        minimo = self.min_df if isinstance(self.min_df, int) else self.min_df * total
        maximo = self.max_df if isinstance(self.max_df, int) else self.max_df * total
        frequencias = frequencias[frequencias["documentos"].between(minimo, maximo)]
        if len(frequencias) == 0:
            raise ValueError("Nenhum termo restou após aplicar min_df e max_df.")
        vocabulario = (frequencias.sort_values(["frequencia", "termo"], ascending=[False, True])
                       .head(self.max_features)["termo"].sort_values().reset_index(drop=True))
        self.contador = CountVectorizer(vocabulary=vocabulario, **self.opcoes)
        self.tfidf = TfidfTransformer(sublinear_tf=self.sublinear_tf)
        textos = lotes_textuais(votos)
        contagens = [self.contador.fit_transform(next(textos))]
        contagens.extend(self.contador.transform(lote) for lote in textos)
        return self.tfidf.fit_transform(vstack(contagens, format="csr"))

    def transform(self, votos):
        contagens = [self.contador.transform(lote) for lote in lotes_textuais(votos)]
        return self.tfidf.transform(vstack(contagens, format="csr"))


class ClassificadorGPU(ClassifierMixin, BaseEstimator):
    def __init__(self, algoritmo, vetorizacao=None, max_iter=500, random_state=42):
        self.algoritmo = algoritmo
        self.vetorizacao = vetorizacao
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, x, y):
        self.classes_, rotulos = np.unique(y, return_inverse=True)
        if self.vetorizacao is None:
            atributos = cp.asarray(x, dtype=cp.float32)
        else:
            self.vetorizador_ = TfidfGPU(**self.vetorizacao)
            atributos = self.vetorizador_.fit_transform(x)

        if self.algoritmo == "mlp":
            self._treinar_mlp(atributos, rotulos)
        else:
            if self.algoritmo == "naive_bayes":
                self.modelo_ = ComplementNB(output_type="cupy")
            else:
                self.modelo_ = LogisticRegression(max_iter=self.max_iter, output_type="cupy")
            self.modelo_.fit(atributos, cp.asarray(rotulos, dtype=cp.int32))
        cp.cuda.Device().synchronize()
        return self

    def _treinar_mlp(self, atributos, rotulos):
        dispositivo = torch.device("cuda", 0)
        torch.manual_seed(self.random_state)
        entradas = torch.from_dlpack(atributos.toarray())
        saidas = torch.as_tensor(rotulos, dtype=torch.long, device=dispositivo)
        self.modelo_ = torch.nn.Sequential(
            torch.nn.Linear(atributos.shape[1], 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, len(self.classes_)),
        ).to(dispositivo)
        otimizador = torch.optim.Adam(self.modelo_.parameters(), lr=0.001)
        perda = torch.nn.CrossEntropyLoss()
        pesos = [camada.weight for camada in (self.modelo_[0], self.modelo_[2])]
        for _ in range(self.max_iter):
            ordem = torch.randperm(len(saidas), device=dispositivo)
            for indices in ordem.split(200):
                otimizador.zero_grad(set_to_none=True)
                custo = perda(self.modelo_(entradas[indices]), saidas[indices])
                custo = custo + 0.0001 * sum(p.square().sum() for p in pesos) / (2 * len(indices))
                custo.backward()
                otimizador.step()
        self.modelo_.eval()

    def predict_proba(self, x):
        if self.vetorizacao is None:
            atributos = cp.asarray(x, dtype=cp.float32)
        else:
            atributos = self.vetorizador_.transform(x)
        if self.algoritmo == "mlp":
            with torch.inference_mode():
                entradas = torch.from_dlpack(atributos.toarray())
                return self.modelo_(entradas).softmax(dim=1).cpu().numpy()
        return cp.asnumpy(self.modelo_.predict_proba(atributos))

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
