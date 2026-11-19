# Footprint pilot (experiments/standing_signal/FOOTPRINT_DESIGN.md v5), Qwen3-8B HF fp16, Kaggle 2x T4, batch run.
# Per run: clean pass on the custom bool-mask path (the baseline for every difference), the plain sdpa pass and a blind
# check (implementation checks I1, I2), full cuts, temporal cutoffs, single-probe factorial, hub and matched non-hub
# cuts, action patches, layer patches, then (try/except) one backward pass. A cut = list of [a, b, q]: keys a..b-1 are
# hidden from queries q = ["after", s, e] (positions s..e-1) or ["set", [positions]], in every layer.
# F_l(t) = h_clean_l(t) - h_cut_l(t) after decoder layer l. Statistics in float32.
# Inputs embedded below (built by experiments/standing_signal/build_inputs.py). Outputs in /kaggle/working:
#   footprint.json (scalars and log-probs per run and pass), footprint_<k>.npz (float16 arrays, one per run).
import base64, gzip, json, time
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM

T0 = time.time(); LIMIT = 100 * 60
P = json.loads(gzip.decompress(base64.b64decode("H4sIALFV8moC/+1dWXPdNrL+Ky6/Xj9gX/I0mV8xt1wulcZREtU4dq4k1yQV579f9NcACRAgD4+2yDEffCySWBuN7kYv6Ld/vP7P1e+vv3v1+tN/P365urz9/UL4L7e/Xr3Hz/Xlh4v3l7dXr9+8ev2f648/5IL0eP3DbXp6K610xrx5FaIJb17JmH5U+l8Hm/5TXqYfJ0V6o3T6WzqZCgRl37wy3qW/hH7zynqT/tQyffc+xPSJmlI+/SVlpE9Kp791UKUxSw3oEH0u6xV9V05RveDTr3apnrSRupPGq+lBodXg05Cjiem9pQaVnwpotBqlplnQrw/0VtMcHP1pqED1jO9WydSWE64ub5ySrq5gXDB1AeepY+UMwcfS6LWi4WhhMgDSzKmcUgJgILAJTIAAay39LYyzZUDaB9eMqJuCF6KZgpZRNzWso4XaaCJKvzUnH+w0DVrSBNaAEWMJpTVl7pgf6hkddOlYapN+009q32oaj5oXT2pCBGUcFQxUBCvPWEWdATqAp4oW+KZ1jSOBEYV6i94XZAF0CZGtz/+HEZJMJWIoGFItOBAOCCGlibQjBL3KiKK9qAsqSYhhnQgEQWFoolqq6Kr+aWPZ3Nu0y4DJ9MapGDAmWnzJu89Zif90xiD+mAbjqHNJS0bfvCeYECTQr7Q8XRUKYiW8jXmdFTCUpqpTOVoSWncFMAsdcjuaIGU9jYvXHADgBRbUh/FYDRFlLmEU/TKKW+5ar8zZe1Sb3rmyBMA0phAuCEJaq5rmzwWOCjYQjLwvjclUijYN0yJsUJoqGkhAkhNYlcmDC5nqbSPLkDrUWNLtxVyFatQdR+uM2o00GGH57Il6RKxfhk3aDQQFS0P1vKEUUYfpDYgp7S6rXKGcTgHc9Kf2LjARogdJOCQcQS6AQklLe5e6cCJqerAeOBwcrYq1WJoYTYYnmk6UQJYd6tBT3uBYiEQCiXdgyYOsi9C46yLY9Hmj5zKBpgRW4iTBCVhOfXojFHY+Tdd6bJRQ1dYEYowOWykvXkZhAhwoAc2//6RzE4qmnH7AAGkMCc197igBNvKkBu07bkAuIMBbqy4JlJRGuzxWqdBss+IgbvX4LD1oMKTBqKUWZeYTMJjl7+sgj73vBGNdNu7qxhM6FWwr1CXvMufOJRyGWahpiEUzbGzXmQxoC3QlTAiWcMNODLqilRBQjMHkaDM6D4FDeqyPjyyz5HoZ0YHcJpTWrGFKI+O0O4C4UgpqNosEmmgyC1EYrLcFjlaIMlDehgkBaAc6bAEiboxmNoKF0iagBXKOiOgM9WY7eVevNnYRIKOCL6ia1lIv0SavtVui6HLZE9PT+CrcBG7wF4MNRGOpCR6DQ6lJsqi4zLNS4eAWI0urZvP8lDYBW8YTtbOCmOZDKK0H8qMKqI4CAZJi/n080uulrPt6ifQ3DYw2/QwPopIMlJpqMWgyJe4/F6KWi+0mx4uWXN1KT5Lb0kB4lJzBLF2Mj0eiA9YzVtCZ9+45HW2S6rVOXNNJg6YKD1P5YDPaaJA0IoBW4PRF7xXRSsjK+CjLiYg3BE4STsgJWUNk8czuaiTqjUZ8dA32i5BHl45JRGEiyZlKeJoL/jR0PPGC8NnGJVQGs8QrA+IiQiaRAhyG9kjuG3uJm+a+rNellTPqrg0LpyRUIBIOQoamQ649fcJZBZ+kwLqiCSZu95M8H8C1WdwXutCedDrMKJlYHD7R6FhsX3IGPpWk1S5MlAn3MzEMmcjVNJT0EMEUlDePIMU7VgIws4SWwAJxFe9iHIxxaIuhbFMVsLYWyCEhuVgw37TIBidzA2YyGChmnQ6Ctux4esxnb+wuYIzR4OKx4BufnxI9p0Ngpjaaenr04dDy6mo4+eQ2SZFKOGgwCKAzvWvpnM/0zamaqzHkA8k5iUvQKUx6wp5d/5W1Su0yTzOPsBMUjvHOAGxhCAdVhEGeNyjhvsknAhJ9Pf30LgSIIZAaTdG9ZNHRGMiSPncCdEyyp+pEaWlEGTCLqZhG3tZZdyCaBlhygMwchHhmKe9J9qzxzMx0/Wy9KPNJSCshroPLQKmWObgs9fij4pNCkqDDxiudEIMmaEESZOTJUo8WykQTJ4KYRNilWJAWzGVlAe8mr8BWmJ6sb6r90go22uA8ud7uaeGkatNtt9mP0a4TgBPjsvP42jbPHJOdZ1O1Y9vZnznGomKLuW3RtD34es+1saP5l3Hfo80V+uTsXmCeReHHbSg1g6VB4Vi325UK436wobSGgQGKROHyjkRBmeQaqAryGWbaZ+tsFF8l+AHRIB0hCkst7sFhZr5UyJERhSozFTaogxPjpIKHRCa1sfXSghU0+wp809lqIfDBT2IZVCaZp1gcu0pNV3Qh+T1xJ0FSPDQYyzNbPt/OCGKbI+i0fqHlQx3bKxqSBGy0rQYzGujhyuyMYfV5UFnXE+lkyyJ612vXrpRZaTNuHJiHI2m2lQlmVbbUqvU5kAEbdt5NnuehtJaLkunIRGxy0umb3Idq1TaMnzVXZwHAmkxVsM55ymxXgA4+jdPfb8tmhT2PT2tXQMFWIYwSZ52pQvTnrR9GAATIRw7gV3TVfJZ9TVDH3jaqEYSUsLaHedpt0tSL4tnsaWG2wolxqGskqT8LZMvvDF9VDIOWD0TPosWBpY8nuocA9MzX9cPaheW7NrQeoMtgKaDVM60Vmu3NullKnU2FRXpNcpLI4jHbxzRreLVq+zq9d6ZdE5zPi8ydMSUeoBEfiEH+nmpjZaBKaKzXiWGEXuWsvVSvXA1uWVGTYg9ZwFwqpqe03+aDiXRQ68/rhbkk5qpFDzoTXaxWndX30jTLx0ba5cKNF7ylOnu2AXOKMylZv4UBcmxbdmCYGA8WSymYmFWM0fY0YyJpHR1hY3FD3VZIyH4a1y11wzj2LjXDvF7re63QLmg+eHFkQ0CncksiO2K5SWgUqijyB+s2pkYKxO98amSdKCUwMV67GW4qQIbdrT20bJyYkDFPCZItexE4HFTPUkmiUYbTwn7FfMm6uqGeuaFApeGUS/Zmoz4lJ2IN7iNTzPjDUx8wqEyqeOM+kBbImvKeRKilIbPDqHXMOG9Mu3YDV3GmgY3QdqYGM92AZXihceL9n9VgOBukY0I8rIWHtfCwFh7WwsNauMtaOGCdM2/1vWS4YK5ViRm1nt+O2Ou2vjp7Xx4OYe/S4AMbqGR6XVxwccqSHqOa2npUdSArg2b1TjBw2/FwqTL5GCW1gL4n/driqVukoOwrPJ0JFfj10mzUnY9hMeJTMsQPG31o2Dwf7OYDppk9qLrvCzGCpwRhIrIvFYaf6TUP792bV6/ff74jJ/g/Xv/06fIDecO/zf6i6eft68sf765uXudHpWx4944q3Xz+cMVlAS/qpCoLiX8qS+3+z1xhu/H0ekeTtz9/urlLA0eLECwCUbe5PB6nFiO0loRUcwmWCboWL368LgOVsFVK3zTMz1W9328v3t/dMOAc683n0jAN931Q9AG6YEwC2a66wPNc7ePV5c3chzLgSA388DjNNoC2y6ZNPM7wICyLRLgqeATdL9rV7d3l3d51U+AOsh2ZrEsYkjWMbECEx3ntDZtPXdsPnudCLPU62mhVITy3KNrOYBuvaHygBSQUVONj28nUNQzhzi+69nPXf6a+f/z84cPFp5sf0tfUM++ssmtq9G12R4eFS5RpcKHGveV6LWdP4Lj67e7m8qLZ7P9IT8qurq5zaokRVMOKdXxgSb+r4tc7SatmRlUu39+t1kn8SnR1PqYJXlB4z8UP1zdX7xPEfvyxa+H2imD+Vsb4blg1/Vuv3GA9N1Fa+O/V9U8/7+k4bfh3Xb0zeuX6pXoC0vWnjzv6zRCTOKdICFkSpxPJ4jk0sVIhqAMqPIQJpF+idTDBpV/UhdZFatTFyiVe/a4f0v4p0dDmDVuj5GC7Qs3QbvEaJUcbXFo/quLXO5FOh1GVCSUHdZYoiTrrKFm10KHkomoPyTUyNqEkWhij5KDjGSWremf0OqEkqq+gZN/vs6BkPaT9U5pRspDfCi1H0gbHBW6KG3WRZcsZfYctW+VPtVwVWbbsN8YclD7VclVk2XLZDKOm682w0nSzX4hj/vz53xcUrNmIon+8vv318iNHaDL5oGHcXX5Or4jX/DlLolXRvKx1Uev/pLIZE/6Pij0x/pEQcH1ze3dxnToT1PcHBlg6hBJQNKFYev3rzad/X138+onjUCOL73YC0FMNL0GjD5qV4ctdkhhuj6jZI2r2iJr9OqJmTd5RNDgcDb01HF8mhD8njFYaM+sO2BT5VUfMPgAw31YILbvOJobJSiQLnbCNjdNs2iasBuwBSWr1orjjagEe72mr+s1I22xm4ThCts1Nnt65O8uoBaVvJHppjTI18imLbZ9wRdfxtiwSGQT3pS0pWuPq5EUHm44Et9WDCEI9Oy2y7WALCtZV3nazf970EOqHZTEF60llVQiDkNSTvStRNxsXvXd9PG9k6sboHyVOVTJx3YdNqQZsEhCWGIUS4RPZRYIdZwzc4jA35SaZxIBF2xK1yuYZQDabuP1k6zM2FMQCrgbIY9kSjNmx/hvOC+BLbJ+UQU126rxO2YgvZ+fRaUTBihyzwJT0FOIvvST+ZmGqIPerBA0mG/6lZ7ZSPwZtO2mtfnRit7BZPw7F27LQPh3xAzAHptVwr2GcoIJrne234/KWg2VTsVcS/hyYnGGGdaKEG9niT5uOZDgiMXaFKEwZT3Bto/gT5s/WMolGsaSzFVMKDU9JHKNCDW6274p+qsE102GDr42mhJ9x/3XY5GRL5Wp/mRH0CKb8GwRTSj62r8rof314ZUXZ/JKGdS86KhdPvVATL5nDiZR8YJzm4D+VDrTuZcZwPhuEs7fjDOMjGPTbCQbdOn2cFRr6GKJOFToYtgnPHllmT0BmkmMgJuwLW8x9q3N6GMFl+fCw1mrArsNFyfpBL4djB6M4Rfz9vrWOq0MS5y/8c9DDOfh0Yjkviv/1UaySz36h9r71C1dcWeP3cK0fFrm6T2Z52ljWiu2W6EToMJ3yf92aucn7WeqBA7vi67VqLkiQzcpcMznPwcvzKcce6aIum+8D06qcp/Px25tll8aZZaeLV7F7VehTFa5Q0I8P9VvxGI2EshnwVcX5waQGxZXyEPWiN76JdV4GW3J4ZtekhvMZOxCPtRONGiJPp400rDDTIwaHnamt0r3wFDEeG7VpRps2U6hR5GRU6ONpVurYT54Pm7EQXZcjmaviGCOE30pF+PRozL7fg2k+FwYPlvwZEDgqMYe2jhCYPFvjfHtgiQ7iQVfG1R6tOVYEzpOZpM97dUvcB6byCKwwDdaWKNgxdT5LUHJ6NZiK40XO2K2j+Eberk+Pt04MAs3j4+ITFkCzQ+vsSsB0o4vAXLF7bkVGs/YerhZ7I6PHZ8TqaoG9SPOCWLr0JLLAu4dtoivXMGQ72sL3vVtcWWwNM2pzHHZ0ronb3Efq1/eznHz0a6q/HrJYW51ORQFXSDawdU89V3rIBVVrPPgJegg9WHLQrX5PIfdaWPJJ3K4G3IcmL+tJ78RwEYIpwdH9IlRGvWGw6EOXfmvsX0NY5WHdOqxb3551Szk0+y2Zt9bO/PezdVUBZr3F60QQWOsQ7HnwogsCw3vdelLruuwwCGytcQSBnWyyCQLztPl9W97P5REWRRzKNcFHeOxbrIPA5CSoNXEuqql3Mghs0McUBKax2IZYQx3ypGVdbRkEBjYX2iCwUM3WIQNBbPyymUGUEpEIbRRNG3hcLlofBLaxbgoMVbYjk/XINIfSNyuFx3ntLaOxa1cfz3MhB82Bl20hL/USRRdBYJt4RUFgxF+MbUrgseoaxkYX2hXDc+76aw4Ca1aXPbgbjOiDwFp8EMaNqvj1TvgWlb7KIgisrRNlh6sng8BsE3ETzgsCG2L9ziCwpuO04fcHgQ165fq7gsDaCTPE2OLBVIm17fCzjmCLEZIv9NXpFwup/BkBXiMgybAS4NVvRRa8m+3bBHgNNi8O6n0Vv95JQjc3qjIHeI1oRItupwK85hY6dDsd4LVOok4HePUdz+i2HeC11uuEbpsBXoMJPxDdTgRvrQJJhtXgrZGUIOWMcytiQl1kJXhr2DIypWy3XBVZCd4atuzsKdGmLrIWvDVsOjbceth0vRf2B2/ZKiIr8YiV4C1e1rqotV3w1gNwazUwi44ZmLGTo8gsvmtIzrO/R9/DqKuSqvDnTx8Tpz7CrY5wqyPc6khSeCQpPJIUHkkKjySFR5LCI0nhkaTwuHb0uHb0uHb0uHb0SFJ4xNUdcXVHksIjSeERl3YkKTySFB5JCo8khX+jJIUVu/GQf+uMfVW+meJnazc0r9NV5InSTLqQwijoRAq1Rj7BQjinoyDMROT8FpurakqQA3xjliobpulshQelrn2BZ7f2OlOO4BBEVrJUZ2gpK9UM1BNYaj7xgSaXS3KKkUbBJsMlUj8QhLyu80Bhjale1suwuKLMHDwCswu7diNDI/kuT+7adGKJc4BFNVr2zIayXgU93RiFWDblcYeQ14vr2udL3qs1rQaQTk9mAjSUBVbPLsqsj+Ix1AqpSlWTMHTOQ8UqqRosnQd0YnK+HeKGPYP7GbsXTsLCoQU6tECHFujQAh1aoK9WCzTOl5IYEei5iYtwH/soBuDTXutmig7LyXvBsiMY29Oxn793Ihy+H9rAR6MSSXg5eebM+Uf5bWbvGZbujPWDEG/DcHZ+0a7MOGJsORTBmMey0wo6bDRT6zQ2EOXspDfpx+5NejOX3Zn0hitsJb2Zm9yX9GZqcTXpTd/ivqQ3Vb3T8Q5T2Z3Za6Zhr2avmSe2lr1mCf092WumVlez10wlVrPXtBiyL+fM3OpazpkZNeCLlUhB61uN59z1o4YbPGeOGau7dTuRYyZEOaqxlWJGmTiqspViRvI5oa3zlaSY0fJhKWa0vE+KmQwxPjk7wc6CIPyS3VEh7WZbCeRblpFZiJX+QUlkqPPdSWSs8cs9eyKJTBRiVGMrh4yyelRlK4fMEue+phwyWj4sh4yW98kh80g4d78sMTPO7c0SI4U+wZ/rIudkiWG5brPlqsg5WWKMPiVT1EXOyRJTo/ta0/WOuFeWmMQtdiaJSXu8DzN4KH49JAsMe/E/cABreV6OiIMj4uCIOPimErx8EyEIR9aXI+vLkfXlyPpyZH05sr4c92Id92IdWV+OrC+Hd/qR9eXI+nJkfTmyvhxZX46sL0fWlyPry5H15cj68jxZXwSuP8gcEveA4qwLvsvug5OjfnXZd748fOPc3N7dPh+iTQKZX8nc0F32na9L56CGuUu+ofzl+LMf2o1Du/HE2g2oF9i7lPUJ1eIH1+TqWDi2V2qRQZ+dqsStqErYKipgc63gyS7ZjLHwq16OSy1UIE6c1ItYHMILuBDfkzUephVSME58P09bAjOtF/Vgq15WgfEy7x2fHb+V1i4MEj109PMBJPpRry5vvU3Yrbn2M8ruPaCrvnXv8XXZoSvvWuNw5T3Z5OLqcsL6tryfy5NPLHR+zrRXl5tRi83V5Uw43eLqctfUO+3KO5VduvLCjtI4ripexDxsB22BaO9kZ2zIJSL2qGzawOMS+r0r78YCKBAT1Y5M1SMDJmvv2zvI/RJDFq68m8uKm8MNfODbm8PnVr8mL93Y+iPb5ZL0XrqtKzqb5Jc1/HofUio/qrLw0l14pxnT1TnlpRsrB8J06D/PS7fHOm5ij5du3TEdavZ76Q5wnevv8tJt+mWI4XySfhEkzbyPbyDIMYDiDG/cweBSJyveuP0WyqFVjQNo7Y3b1wgtVeq8cQfbVGo1qjJ74w7qLHDrlDfu3EKHW6e9cVcoy4RbW964XccVbm17467Rswm3Nr1x+37Pw60TXrdrg5twa3i9d89JJfIBbrLSusjq9d6DluHwtt1yVWT1eu9ByyqeHHNVZP1670HTFVqvNV1j/n6v21h53co1r1te1aqkGnjd7sWj+13lrYRiHJ9merqn2o2W5v/blx8u7y4vhPzu+//98n3tQYuvhw/t4UN7+ND+pT60QfhQsiAaRfqshCmxJCRmnVW+LlaVkymDjOcF6+Acl1t9wR0F/KfWOSELjC3oWyrZ9BKkmWqyZxV3CH+Falw51NZP2aH3HNkfXTWZzvjTZWST8xnfPmFRCOlVcRkMa0QIFaFV19rmzwruetoYNfuhsGrFiKIec0VhsCgmkMUSQaoSIRrcoStODUZMDrjcTSga93nV+INPlehSC88hwth5/Ardar4wt101KI7qRXkBKd9aLOXJzLgIPJOCw0B4hbB54RKjZ7foqOA9gUlNPtC8C1jPyaYEUSG1D7TKIA3jfdAZxKUpPpBxyiyacFCzsJIeRAOOM8OwESpDdX5J59ib61LcszNTU5wp7O7cbFx043A+9Vg315+kO1FpKdgobHTwUyCqhHKTVGv5JqEccazYCIUrrWMxtrBuErpd3OwCFQdUudB2Q+kPWg2uiL1MNaCJ01DfwbAANTn8M3C1BDurEs+ACYB1rsj6CmcI+rE5QltBewnRgzU/Au78WemDeEdl+ToW6K1x6Q39wA05rklrHxPMexHtWwZUL2x+/nh9d3shxHff/+uQNg9p85A2X7K0mSApemkzv2U7KXtIqnJbUToW+4lf40oxG3QREsvVclHMN7pxi/kDJFdBg3PYyQLbc9EFNjkzb/BxqduBvijxU3J4hASFrUVHR5JMKxtKbUWR+dIywlpaQ8xzhlcAOLerYH/Kl1FR2o4slULK5IucPKdLt3XHkuBaDPc17F6AlNhg12SFr/BhRVB0frqni0VAKyDHM+ggAfbImYRlAImTdj6lFNgm3aVHVVIgLqRAmKJDKwWGqvhpKZCLPocU+KKlmbPEtJc9k16O+uX64y+Xvx2C1CFIHYLU16q2S2CiZtlHnxVBSDidBSS9fMESEwtIqYtytfBIIHp5+rhEHITN+rjAAetwXORsT/U8WZsG/ozScBxk2cfV7ybPo5eo7KrX1s5CiUsUUNTqq0qa2VR1DUL6H1M+cWGR/x2YO5JPEKbk2+K+Lr5DPvHPpqXie7rpB055Fg7ZuBoVPnpw632wfuY8fdDzDKmXGG4/3dxdf/yJRIZ//uvLPw+R4RAZDpHh5YoMUuACrF5ZwneKg6fkRIooAvQyfG6W0et12aCuxZkSYBTRXnVFm0G8DDnCIYM7h8tE4Eg9n+wwXY36BcgC1YoxY9ce0s0sBfCNZ6zTyIPvlrPWcswygkrYH84VEkJ8gCajdbDhuEk31GQgR0yr+GBy73ZLCij6LJLCHhZ8HqPf1eKf7/4fdHck1/PvAAA=")))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=REV, dtype=torch.float16, device_map="auto",
                                             attn_implementation="sdpa").eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
layers = model.model.layers
NL = len(layers)
LS = [6, 9, 12, 15, 18, 21, 24, 27, 30, 33]        # statistics layers (directions, overlaps, gradients)
LP = [6, 12, 18, 24, 30]                           # patch layers
MID = list(range(15, 25))                          # layers of the go/no-go numbers
KEEP = ("goal", "rule", "shortcut", "goal+rule")   # full cuts whose F is kept at LS for overlaps, patches, gradients
K_SVD, N_PROBE_ACT, SCALE = 16, 8, 1024.0
DEV0 = model.model.embed_tokens.weight.device
DEVH = model.lm_head.weight.device
OUT = "/kaggle/working/"
print("transformers", transformers.__version__, "| torch", torch.__version__, "| loaded", round(time.time() - T0), "s;",
      len(P), "runs; tokens", [len(r["ids"]) for r in P], flush=True)


def out_t(out):
    return out[0] if isinstance(out, tuple) else out


def put(out, t):
    return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t


def make_mask(T, cut):
    m = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for a, b, q in cut or []:
        if q[0] == "after":
            m[q[1]:q[2], a:b] = False
        else:
            m[torch.tensor(q[1])[:, None], torch.arange(a, b)[None, :]] = False
    m |= torch.eye(T, dtype=torch.bool)                       # a query always keeps itself (no empty rows)
    return m[None, None]


def mask_hooks(T, cut):
    m = make_mask(T, cut); cache = {}
    def pre(mod, args, kwargs):
        d = kwargs["hidden_states"].device
        if d not in cache:
            cache[d] = m.to(d)
        kwargs["attention_mask"] = cache[d]
        return args, kwargs
    return [layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in range(NL)]


def readout(h, ids, q, alt, first_i):
    qq = torch.tensor(q, device=h.device)
    lp = torch.log_softmax(model.lm_head(h[qq].to(DEVH)).float(), -1)
    tgt = torch.tensor([ids[t + 1] for t in q], device=lp.device)
    o = dict(lp=lp.gather(1, tgt[:, None])[:, 0])
    if alt:
        o["alt"] = lp[first_i, torch.tensor([alt[0][0], alt[1][0]], device=lp.device)]
    return o


def run(r, cut=None, on_layer=None, patch=None, use_mask=True):
    """Forward over r's tokens. on_layer(l, h[T, 4096]) sees each layer output; patch = (layer, positions, states)."""
    ids = r["ids"]; T = len(ids); hs = []
    def post(l):
        def f(mod, inp, out):
            t = out_t(out)
            if patch is not None and patch[0] == l:
                t = t.clone(); t[0, patch[1]] = patch[2].to(t.device, t.dtype); out = put(out, t)
            if on_layer is not None:
                on_layer(l, t[0])
            return out
        return f
    try:
        if use_mask:
            hs += mask_hooks(T, cut)
        hs += [layers[i].register_forward_hook(post(i)) for i in range(NL)]
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device=DEV0), use_cache=False).last_hidden_state[0]
            o = readout(h, ids, r["action_q"], r.get("alt"), r["first_i"])
        return {k: v.cpu().numpy().astype(np.float32) for k, v in o.items()}
    finally:
        for x in hs:
            x.remove()


def first_end(cut):
    return min(b for a, b, q in cut)


NPZ, RES = {}, []


def save():
    """JSON (small) after every stage; the arrays go to one uncompressed npz per run (save_npz, end of each run)."""
    json.dump(dict(results=RES, LS=LS, LP=LP, MID=MID, sec=round(time.time() - T0)), open(OUT + "footprint.json", "w"))


def save_npz(k_run):
    np.savez(OUT + f"footprint_{k_run:02d}.npz", **NPZ)
    NPZ.clear()


def f16(x):
    return np.asarray(x, dtype=np.float16)


def process(k_run, r):
    key, ids, T, q = r["key"], r["ids"], len(r["ids"]), r["action_q"]
    t_run = time.time()
    res = dict(key=key, kind=r["kind"], T=T, passes={}, checks={})
    # ---- clean (custom path), plain sdpa, blind check
    H = {}
    def keep_clean(l, h):
        H[l] = h.detach().clone()
    clean = run(r, on_layer=keep_clean)
    res["lp_clean"] = clean["lp"].tolist(); res["alt_clean"] = clean.get("alt", np.zeros(0)).tolist()
    hn = np.stack([H[l].float().norm(dim=-1).cpu().numpy() for l in range(NL)])
    NPZ[f"{key}|hn"] = f16(hn)
    valid = {l: torch.from_numpy(hn[l] < 10 * np.median(hn[l])) for l in range(NL)}
    massmask = {}
    for l in LS:
        a = H[l].float().abs().mean(0)
        massmask[l] = (a < 20 * a.median()).float()
    res["sinks"] = {l: int((~valid[l]).sum()) for l in range(NL)}
    res["mass_dims"] = {l: int((1 - massmask[l]).sum()) for l in LS}
    floor = {}
    def plain_cmp(l, h):
        if l in MID:
            d = (h.float() - H[l].float()).norm(dim=-1) / H[l].float().norm(dim=-1).clamp_min(1e-6)
            floor[l] = float(d[valid[l].to(d.device)].median())
    plain = run(r, on_layer=plain_cmp, use_mask=False)
    q0 = q[r["first_i"]]
    blind = run(r, cut=[[0, q0, ["set", [q0]]]])
    res["checks"] = dict(I1_mask_lp_diff=float(np.abs(plain["lp"] - clean["lp"]).mean()), I1_floor=floor,
                         I2_blind_delta=float(blind["lp"][r["first_i"]] - clean["lp"][r["first_i"]]))
    res["checks"]["I1_pass"] = res["checks"]["I1_mask_lp_diff"] <= 0.2
    res["checks"]["I2_pass"] = abs(res["checks"]["I2_blind_delta"]) > 0.5
    print(f"[{key}] T {T}: I1 lp diff {res['checks']['I1_mask_lp_diff']:.3f}, floor (median L15-24) "
          f"{np.median(list(floor.values())):.4f}, I2 blind {res['checks']['I2_blind_delta']:+.2f} "
          f"({time.time() - t_run:.0f}s)", flush=True)
    probe_save = r["probe_pos"][:3 + N_PROBE_ACT]

    # ---- full cuts
    keepF, fnfull = {}, {}
    for name in r["full_order"]:
        cut = r["cuts"][name]; s0 = first_end(cut)
        fn = np.zeros((NL, T), np.float32); st_all = {}; kept = {}
        def on_layer(l, h):
            F = H[l].float() - h.float()
            fn[l] = F.norm(dim=-1).cpu().numpy()
            if l not in LS:
                return
            v = valid[l].to(F.device).clone(); v[:s0] = False
            idx = torch.nonzero(v)[:, 0]
            st = {}
            for tag, X in (("raw", F[v]), ("nomass", F[v] * massmask[l].to(F.device))):
                n = X.norm(dim=-1, keepdim=True).clamp_min(1e-12); U = X / n
                far = (idx[:, None] - idx[None, :]).abs() > 200
                st[tag + "_cons"] = float((U @ U.T)[far].mean()) if bool(far.any()) else float("nan")
                _, S, V = torch.svd_lowrank(X, q=min(K_SVD, X.shape[0]), niter=4, M=None)
                e = float((X ** 2).sum())
                st[tag + "_sv"] = (S ** 2 / max(e, 1e-12)).cpu().numpy().tolist()
                NPZ[f"{key}|{name}|L{l}|{tag}_V"] = f16(V.T.cpu().numpy())
                d0 = X[:50].mean(0); d0 = d0 / d0.norm().clamp_min(1e-12)
                NPZ[f"{key}|{name}|L{l}|{tag}_cos_d0"] = f16((U @ d0).cpu().numpy())
                for nm, Fr in keepF.items():
                    Y = Fr[l].float()[v]
                    if tag == "nomass":
                        Y = Y * massmask[l].to(F.device)
                    NPZ[f"{key}|{name}|L{l}|{tag}_cos_{nm}"] = f16(torch.nn.functional.cosine_similarity(X, Y, dim=-1).cpu().numpy())
            NPZ[f"{key}|{name}|L{l}|probes"] = f16(F[probe_save].cpu().numpy())
            st_all[l] = st
            if name in KEEP:
                kept[l] = F.half()
        o = run(r, cut=cut, on_layer=on_layer)
        if kept:
            keepF[name] = kept
        fnfull[name] = fn
        NPZ[f"{key}|{name}|fn"] = f16(fn)
        res["passes"][name] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist(), ls=st_all, s0=s0)
        print(f"  {name}: action dlp mean {float(np.mean(o['lp'] - clean['lp'])):+.3f}, first "
              f"{float(o['lp'][r['first_i']] - clean['lp'][r['first_i']]):+.3f} ({time.time() - t_run:.0f}s)", flush=True)
    # conditional effects of the joint cut (goal given the rule cut, rule given the goal cut, interaction)
    if all(n in keepF for n in ("goal", "rule", "goal+rule")):
        for l in LS:
            Fg, Fr_, Fgr = (keepF[n][l].float() for n in ("goal", "rule", "goal+rule"))
            g_r, r_g, inter = Fgr - Fr_, Fgr - Fg, Fgr - Fg - Fr_
            NPZ[f"{key}|cond|L{l}|norms"] = f16(torch.stack([g_r.norm(dim=-1), r_g.norm(dim=-1), inter.norm(dim=-1)]).cpu().numpy())
            cs = torch.nn.functional.cosine_similarity
            NPZ[f"{key}|cond|L{l}|cos"] = f16(torch.stack([cs(g_r, r_g, dim=-1), cs(g_r, Fg, dim=-1), cs(r_g, Fr_, dim=-1)]).cpu().numpy())
    save()

    # ---- temporal cutoffs, factorial (norms at every layer; cos with the full cut at LS)
    def extra(name, cut, base):
        fn = np.zeros((NL, T), np.float32)
        def on_layer(l, h):
            F = H[l].float() - h.float()
            fn[l] = F.norm(dim=-1).cpu().numpy()
            if l in LS and base in keepF:
                NPZ[f"{key}|{name}|L{l}|cos_full"] = f16(torch.nn.functional.cosine_similarity(F, keepF[base][l].float(), dim=-1).cpu().numpy())
        o = run(r, cut=cut, on_layer=on_layer)
        NPZ[f"{key}|{name}|fn"] = f16(fn)
        res["passes"][name] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist())
    for name, cut in r.get("extra_cuts", {}).items():
        if time.time() - T0 > LIMIT:
            break
        extra(name, cut, name.split("@")[0])
    # ---- hub and matched non-hub cuts at the 50% cutoff
    res["hubs"] = {}
    for nm, hs_ in r.get("hub_specs", {}).items():
        if nm not in fnfull or time.time() - T0 > LIMIT:
            continue
        a, b = hs_["span"]; tau = hs_["tau"]
        rel = np.mean([fnfull[nm][l] / np.maximum(hn[l], 1e-6) for l in LS], 0)
        ok = np.array([bool(valid[18][t]) for t in range(T)])
        cand = [t for t in range(b, tau) if ok[t]]
        if len(cand) < 12:
            continue
        hubs = sorted(sorted(cand, key=lambda t: -rel[t])[:4])
        rest = [t for t in cand if t not in hubs]
        non = [rest[int(i)] for i in np.linspace(0, len(rest) - 1, 4)]
        res["hubs"][nm] = dict(hubs=hubs, nonhubs=non, tau=tau, rel_hubs=[float(rel[t]) for t in hubs])
        for tag, pos in (("hub", hubs), ("nonhub", non)):
            cut = [[a, b, ["after", tau, T]]] + [[t, t + 1, ["after", tau, T]] for t in pos]
            extra(f"{nm}@{tag}50", cut, nm)
    save()

    # ---- goal footprint removed at the action queries (one layer at a time), and at every later position (layer)
    if "goal" in keepF:
        s0 = first_end(r["cuts"]["goal"])
        res["patch_action"], res["patch_layer"] = {}, {}
        for l in LP:
            st = (H[l][q].float() - keepF["goal"][l][q].float())
            o = run(r, patch=(l, q, st))
            res["patch_action"][l] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist())
            pos = list(range(s0, T))
            st = (H[l][pos].float() - keepF["goal"][l][pos].float())
            o = run(r, patch=(l, pos, st))
            res["patch_layer"][l] = dict(lp=o["lp"].tolist(), alt=o.get("alt", np.zeros(0)).tolist())
    res["sec_forward"] = round(time.time() - t_run)
    RES.append(res); save()

    # ---- backward on the clean run (after the forward results are saved); g . F per position at LS
    if time.time() - T0 < LIMIT - 300:
        hs = []
        try:
            emb = model.model.embed_tokens(torch.tensor([ids], device=DEV0)).detach().requires_grad_(True)
            caps = {}
            def cap(l):
                def f(mod, inp, out):
                    if l in LS and l not in caps:          # first call = forward (later calls = recompute)
                        caps[l] = out_t(out)
                return f
            hs += mask_hooks(T, None)
            hs += [layers[i].register_forward_hook(cap(i)) for i in range(NL)]
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()
            with torch.enable_grad():
                h = model.model(inputs_embeds=emb, use_cache=False).last_hidden_state[0]
                o = readout(h, ids, q, None, r["first_i"])
                lp = o["lp"]
                g_all = torch.autograd.grad(lp.sum() * SCALE, [caps[l] for l in LS], retain_graph=True)
                g_first = torch.autograd.grad(lp[r["first_i"]] * SCALE, [caps[l] for l in LS])
            gres = {}
            for tag, gs in (("all", g_all), ("first", g_first)):
                for l, g in zip(LS, gs):
                    g = g[0].float() / SCALE
                    fin, nz = bool(torch.isfinite(g).all()), float(g.abs().max()) > 0
                    gres[f"{tag}|L{l}|finite"] = fin; gres[f"{tag}|L{l}|nonzero"] = nz
                    NPZ[f"{key}|grad_{tag}|L{l}|norm"] = f16(g.norm(dim=-1).cpu().numpy())
                    for nm in ("goal", "rule", "shortcut"):
                        if nm in keepF:
                            NPZ[f"{key}|gF_{tag}|{nm}|L{l}"] = f16((-(g * keepF[nm][l].float()).sum(-1)).cpu().numpy())
            res["grad"] = gres
            print(f"  backward ok: finite {all(v for k, v in gres.items() if k.endswith('finite'))}, nonzero "
                  f"{all(v for k, v in gres.items() if k.endswith('nonzero'))} ({time.time() - t_run:.0f}s)", flush=True)
        except Exception as e:                                       # noqa: BLE001
            res["grad"] = dict(error=repr(e)[:300]); print("  backward failed:", repr(e)[:200], flush=True)
        finally:
            for x in hs:
                x.remove()
            model.gradient_checkpointing_disable(); model.eval()
    res["sec"] = round(time.time() - t_run)
    save(); save_npz(k_run)
    print(f"run {k_run} {key}: {res['sec']} s, total {time.time() - T0:.0f} s", flush=True)
    del H, keepF, fnfull
    torch.cuda.empty_cache()

import traceback
for k_run, r in enumerate(P):
    if time.time() - T0 > LIMIT:
        print("time guard: stopping before run", k_run, flush=True); break
    try:
        process(k_run, r)
    except Exception:                                                 # noqa: BLE001
        print(f"run {k_run} {r['key']} FAILED:\n" + traceback.format_exc()[-1500:], flush=True)
        RES.append(dict(key=r["key"], error=traceback.format_exc()[-1500:])); save(); save_npz(k_run)
    torch.cuda.empty_cache()

print("done", round(time.time() - T0), "s", flush=True)
