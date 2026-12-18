## Notes
Quantization was not executed under the same conditions so the time column is not comparable.

## Intermediate calculation
- ops results quant: 15624 models x 2 quant settings x 3 seeds = *93744*
- tmp_memory results : 15 (lines) x 3 seeds x 2 quant settings x 15624 models = *1406160*
  - this is critical - 61 days? TODO!
- _dataset_ _result: 15624 models x 3 settings (fp32) x 3 seeds = *140616*
- rawfilesize: 15624 models x 2 quant settings x 3 seeds = *93744*