"""CPU smoke test of the whole pipeline on a tiny model. Run: python tests/test_smoke.py <data_dir> <tokenizer.json>"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm.config import ModelConfig, TrainConfig
from slm.generator import Generator
from slm.tokenizer import BPETokenizer
from slm.trainer import Trainer, load_model

data_dir, tok_path = sys.argv[1], sys.argv[2]
tok = BPETokenizer.load(tok_path)
mcfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=2, n_head=2, n_embd=64, dropout=0.0)
tcfg = TrainConfig(batch_size=8, max_iters=40, eval_interval=20, eval_iters=2, warmup_iters=5, lr_decay_iters=40)

with tempfile.TemporaryDirectory() as out:
    tr = Trainer(mcfg, tcfg, data_dir, out, device="cpu")
    hist = tr.train(log_every=10)
    assert hist[-1]["train_loss"] < hist[0]["train_loss"], "loss did not decrease"
    tcfg.max_iters = 60
    tr2 = Trainer(mcfg, tcfg, data_dir, out, device="cpu")
    assert tr2.resume() and tr2.step == 40
    tr2.train(log_every=100)
    model = load_model(Path(out) / "best.pt")
    print(Generator(model, tok).generate("A class diagram", max_new_tokens=20, seed=0))
print("SMOKE TEST PASSED")
