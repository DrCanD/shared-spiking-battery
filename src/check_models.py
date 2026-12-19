"""A short CPU check with synthetic inputs. No training or downloads."""
import torch
from common import jobs, seed
from models import build

def main():
    seed(42)
    torch.set_num_threads(2)
    x = torch.rand(2, 301, 4)
    mask = torch.ones(2, 301)
    for job in jobs("primary"):
        if job["seed"] != 42:
            continue
        model, _ = build(job, device="cpu", fast=False)
        model.eval()
        with torch.inference_mode():
            full, spikes = model(x, mask)
            short, short_spikes = model(x[:, :121], mask[:, :121])
        if not torch.isfinite(full).all() or full.shape != mask.shape:
            raise ValueError(f"Invalid model output for {job['id']}")
        torch.testing.assert_close(full[:, :121], short, atol=1e-5, rtol=1e-5)
        if job["family"] == "snn":
            torch.testing.assert_close(spikes[0][:, :121], short_spikes[0])
        print(job["id"], "passed")

if __name__ == "__main__":
    main()
