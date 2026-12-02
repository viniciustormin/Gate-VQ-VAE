import pytest
import torch


@pytest.fixture(autouse=True)
def one_thread():
    # A igualdade bit a bit entre duas execuções exige ordem de soma fixa: com várias threads, as
    # convoluções na CPU somam em ordem diferente (medido: pesos divergem em ~3e-3 após 100 passos).
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)
