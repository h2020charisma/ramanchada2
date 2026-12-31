# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/h2020charisma/ramanchada2/blob/COVERAGE-REPORT/htmlcov/index.html)

| Name                                                                       |    Stmts |     Miss |   Cover |   Missing |
|--------------------------------------------------------------------------- | -------: | -------: | ------: | --------: |
| src/ramanchada2/\_\_init\_\_.py                                            |       29 |        4 |     86% |   133-136 |
| src/ramanchada2/\_\_main\_\_.py                                            |        0 |        0 |    100% |           |
| src/ramanchada2/auxiliary/\_\_init\_\_.py                                  |        0 |        0 |    100% |           |
| src/ramanchada2/auxiliary/spectra/\_\_init\_\_.py                          |        1 |        0 |    100% |           |
| src/ramanchada2/auxiliary/spectra/datasets2/\_\_init\_\_.py                |       19 |        2 |     89% | 1395-1396 |
| src/ramanchada2/auxiliary/spectra/simulated/\_\_init\_\_.py                |        5 |        0 |    100% |           |
| src/ramanchada2/io/HSDS.py                                                 |       92 |       58 |     37% |20-64, 89-91, 101, 109-112, 116-128 |
| src/ramanchada2/io/\_\_init\_\_.py                                         |        0 |        0 |    100% |           |
| src/ramanchada2/io/experimental/\_\_init\_\_.py                            |        3 |        0 |    100% |           |
| src/ramanchada2/io/experimental/bw\_format.py                              |       16 |        0 |    100% |           |
| src/ramanchada2/io/experimental/lightnovo\_tsv.py                          |       12 |        1 |     92% |        14 |
| src/ramanchada2/io/experimental/neegala\_format.py                         |       12 |        1 |     92% |        12 |
| src/ramanchada2/io/experimental/rc1\_parser/\_\_init\_\_.py                |        1 |        0 |    100% |           |
| src/ramanchada2/io/experimental/rc1\_parser/binary\_readers.py             |      143 |      136 |      5% |16-37, 41-116, 120-125, 130-134, 138-202 |
| src/ramanchada2/io/experimental/rc1\_parser/io.py                          |       50 |       11 |     78% |20, 22, 26, 28, 32, 38, 62-66 |
| src/ramanchada2/io/experimental/rc1\_parser/third\_party\_readers.py       |       35 |        1 |     97% |        29 |
| src/ramanchada2/io/experimental/rc1\_parser/txt\_format\_readers.py        |      133 |       36 |     73% |11-43, 101-102, 112-117, 151, 153, 192-193 |
| src/ramanchada2/io/experimental/read\_csv.py                               |       11 |        5 |     55% |     12-19 |
| src/ramanchada2/io/experimental/read\_spe.py                               |       11 |        1 |     91% |         8 |
| src/ramanchada2/io/experimental/read\_txt.py                               |       43 |        0 |    100% |           |
| src/ramanchada2/io/experimental/rruf\_format.py                            |       28 |        1 |     96% |        45 |
| src/ramanchada2/io/output/\_\_init\_\_.py                                  |        0 |        0 |    100% |           |
| src/ramanchada2/io/output/write\_csv.py                                    |        3 |        1 |     67% |         5 |
| src/ramanchada2/io/simulated/\_\_init\_\_.py                               |        1 |        0 |    100% |           |
| src/ramanchada2/io/simulated/crystal/\_\_init\_\_.py                       |        0 |        0 |    100% |           |
| src/ramanchada2/io/simulated/crystal/discrete\_lines\_dat.py               |        6 |        0 |    100% |           |
| src/ramanchada2/io/simulated/crystal/discrete\_lines\_out.py               |       46 |        2 |     96% |    29, 34 |
| src/ramanchada2/io/simulated/lines\_from\_raw\_dat.py                      |        8 |        3 |     62% |      9-11 |
| src/ramanchada2/io/simulated/read\_simulated\_lines.py                     |       38 |       29 |     24% |     21-54 |
| src/ramanchada2/io/simulated/vasp/\_\_init\_\_.py                          |        0 |        0 |    100% |           |
| src/ramanchada2/io/simulated/vasp/vasp\_simulation\_dat.py                 |       19 |        0 |    100% |           |
| src/ramanchada2/misc/\_\_init\_\_.py                                       |        0 |        0 |    100% |           |
| src/ramanchada2/misc/base\_class.py                                        |       20 |       11 |     45% |3, 6, 12, 16, 20-26 |
| src/ramanchada2/misc/constants.py                                          |       34 |        0 |    100% |           |
| src/ramanchada2/misc/exceptions.py                                         |        6 |        0 |    100% |           |
| src/ramanchada2/misc/plot\_style.py                                        |       58 |        2 |     97% |   182-183 |
| src/ramanchada2/misc/plottable.py                                          |       20 |        1 |     95% |        28 |
| src/ramanchada2/misc/spectrum\_deco/\_\_init\_\_.py                        |        5 |        0 |    100% |           |
| src/ramanchada2/misc/spectrum\_deco/dynamically\_added.py                  |        3 |        0 |    100% |           |
| src/ramanchada2/misc/spectrum\_deco/spectrum\_constructor.py               |       21 |        1 |     95% |        23 |
| src/ramanchada2/misc/spectrum\_deco/spectrum\_filter.py                    |       20 |        1 |     95% |        23 |
| src/ramanchada2/misc/spectrum\_deco/spectrum\_method.py                    |       11 |        1 |     91% |        13 |
| src/ramanchada2/misc/types/\_\_init\_\_.py                                 |        3 |        0 |    100% |           |
| src/ramanchada2/misc/types/fit\_peaks\_result.py                           |      184 |       28 |     85% |91-94, 165, 175, 228-233, 259, 262-276 |
| src/ramanchada2/misc/types/peak\_candidates.py                             |       91 |       28 |     69% |28, 35, 38, 48-49, 52-57, 65, 69, 73, 77, 81, 89, 95, 102, 105-106, 109, 116, 122-123, 126, 132, 135 |
| src/ramanchada2/misc/types/positive\_not\_multiple.py                      |        2 |        0 |    100% |           |
| src/ramanchada2/misc/types/pydantic\_base\_model.py                        |       12 |        2 |     83% |    13, 23 |
| src/ramanchada2/misc/types/spectrum/\_\_init\_\_.py                        |        2 |        0 |    100% |           |
| src/ramanchada2/misc/types/spectrum/applied\_processings.py                |       50 |        2 |     96% |    29, 65 |
| src/ramanchada2/misc/types/spectrum/metadata.py                            |       60 |       12 |     80% |31-36, 50-51, 58, 62, 78, 99 |
| src/ramanchada2/misc/utils/\_\_init\_\_.py                                 |        4 |        0 |    100% |           |
| src/ramanchada2/misc/utils/argmin2d.py                                     |       66 |       22 |     67% |11, 32-33, 65, 80-81, 90-105 |
| src/ramanchada2/misc/utils/matchsets.py                                    |      292 |      156 |     47% |28, 39, 60-61, 124-149, 165-238, 273-331, 347-383, 390-437, 508-509, 515, 521, 628-629 |
| src/ramanchada2/misc/utils/poly\_params.py                                 |       22 |       18 |     18% |5-16, 20-22, 37-39 |
| src/ramanchada2/misc/utils/ramanshift\_to\_wavelength.py                   |       28 |        1 |     96% |        27 |
| src/ramanchada2/misc/utils/rough\_poly2\_calibration.py                    |       44 |       36 |     18% |13-41, 45-52 |
| src/ramanchada2/misc/utils/significant\_peaks.py                           |       12 |        9 |     25% |5-10, 14-16 |
| src/ramanchada2/misc/utils/svd.py                                          |       13 |       10 |     23% |8-13, 17-20 |
| src/ramanchada2/protocols/\_\_init\_\_.py                                  |        0 |        0 |    100% |           |
| src/ramanchada2/protocols/calib\_ne\_si\_argmin2d\_iter\_gg.py             |       42 |       42 |      0% |     1-128 |
| src/ramanchada2/protocols/calibration/\_\_init\_\_.py                      |        3 |        0 |    100% |           |
| src/ramanchada2/protocols/calibration/calibration\_component.py            |       86 |       25 |     71% |18, 46, 59, 66-78, 82, 87, 92-93, 95, 105, 118-143, 169-183 |
| src/ramanchada2/protocols/calibration/calibration\_model.py                |      161 |       13 |     92% |135, 143, 173, 175, 238, 240, 313, 315, 317, 328-329, 349, 351 |
| src/ramanchada2/protocols/calibration/figures.py                           |      298 |        4 |     99% |55, 238, 241, 388 |
| src/ramanchada2/protocols/calibration/interpolators.py                     |      260 |       41 |     84% |94, 110, 137-139, 144-146, 156, 167-175, 178, 192, 281, 318-319, 323-325, 337, 368, 379, 384, 388-401, 404, 420-424, 427, 461, 480, 490 |
| src/ramanchada2/protocols/calibration/qmatch.py                            |      306 |      152 |     50% |13-15, 19, 23-32, 58-73, 81-101, 141-149, 161, 169-170, 193, 195-202, 238-277, 295-370, 405-408, 436-461, 499-500 |
| src/ramanchada2/protocols/calibration/resolution.py                        |      228 |       11 |     95% |102, 155, 177, 211, 263, 268, 272, 335, 339, 378, 433 |
| src/ramanchada2/protocols/calibration/serialization.py                     |      355 |       23 |     94% |55, 139, 149, 163, 183, 191, 195, 197, 200, 206-207, 211, 216, 230-231, 253, 295-296, 299, 449, 496-497, 507 |
| src/ramanchada2/protocols/calibration/xcalibration.py                      |      321 |       66 |     79% |55, 180, 183, 189-201, 204-217, 219, 265, 274, 276, 279-280, 306-315, 323-325, 357, 374, 422, 472, 494-502, 507, 545-577, 600, 614-617, 656 |
| src/ramanchada2/protocols/calibration/ycalibration.py                      |      253 |       20 |     92% |116, 172-173, 177, 283, 332-333, 335-337, 340, 343-362, 386, 427 |
| src/ramanchada2/protocols/metadata\_helper.py                              |       22 |       10 |     55% |3, 8, 11, 16, 21, 26, 29-32 |
| src/ramanchada2/protocols/spectraframe.py                                  |       86 |       12 |     86% |50-51, 54-57, 75, 84-88, 94 |
| src/ramanchada2/protocols/twinning.py                                      |      392 |       13 |     97% |93, 112, 364, 416, 421, 494, 529, 571, 599, 624, 717, 794, 970 |
| src/ramanchada2/protocols/twinning\_figures.py                             |      138 |        2 |     99% |    53, 75 |
| src/ramanchada2/spectral\_components/\_\_init\_\_.py                       |        3 |        0 |    100% |           |
| src/ramanchada2/spectral\_components/baseline/\_\_init\_\_.py              |        0 |        0 |    100% |           |
| src/ramanchada2/spectral\_components/baseline/analytical.py                |        0 |        0 |    100% |           |
| src/ramanchada2/spectral\_components/baseline/baseline\_base.py            |        2 |        2 |      0% |       1-4 |
| src/ramanchada2/spectral\_components/baseline/numerical.py                 |        3 |        3 |      0% |       1-5 |
| src/ramanchada2/spectral\_components/peak\_profile/\_\_init\_\_.py         |        2 |        0 |    100% |           |
| src/ramanchada2/spectral\_components/peak\_profile/delta.py                |       24 |       24 |      0% |      3-34 |
| src/ramanchada2/spectral\_components/peak\_profile/gauss.py                |       24 |       11 |     54% |13-18, 21-22, 26, 30, 34 |
| src/ramanchada2/spectral\_components/peak\_profile/voigt.py                |        4 |        1 |     75% |         8 |
| src/ramanchada2/spectral\_components/spectral\_component.py                |        8 |        3 |     62% |     11-13 |
| src/ramanchada2/spectral\_components/spectral\_component\_collection.py    |       47 |       33 |     30% |14-18, 21, 26-27, 30-31, 38-39, 42-43, 46-65 |
| src/ramanchada2/spectral\_components/spectral\_peak.py                     |       27 |       13 |     52% | 14, 17-30 |
| src/ramanchada2/spectrum/\_\_init\_\_.py                                   |       18 |        0 |    100% |           |
| src/ramanchada2/spectrum/arithmetics/\_\_init\_\_.py                       |        3 |        0 |    100% |           |
| src/ramanchada2/spectrum/arithmetics/add.py                                |       20 |        8 |     60% | 20, 22-29 |
| src/ramanchada2/spectrum/arithmetics/mul.py                                |       20 |        7 |     65% |19-21, 23-25, 29 |
| src/ramanchada2/spectrum/arithmetics/sub.py                                |       20 |       11 |     45% |     18-29 |
| src/ramanchada2/spectrum/arithmetics/truediv.py                            |       20 |        7 |     65% |18-20, 22-24, 28 |
| src/ramanchada2/spectrum/baseline/\_\_init\_\_.py                          |        3 |        0 |    100% |           |
| src/ramanchada2/spectrum/baseline/add\_baseline.py                         |       34 |        1 |     97% |        66 |
| src/ramanchada2/spectrum/baseline/baseline\_rc1.py                         |       45 |        0 |    100% |           |
| src/ramanchada2/spectrum/baseline/moving\_minimum.py                       |       17 |        1 |     94% |        29 |
| src/ramanchada2/spectrum/calc/\_\_init\_\_.py                              |        3 |        0 |    100% |           |
| src/ramanchada2/spectrum/calc/central\_moments.py                          |       22 |        0 |    100% |           |
| src/ramanchada2/spectrum/calibration/\_\_init\_\_.py                       |        3 |        0 |    100% |           |
| src/ramanchada2/spectrum/calibration/by\_deltas.py                         |      189 |      147 |     22% |20-36, 39-48, 87-144, 156-174, 209-233, 257-277, 281-288, 292-296, 324-345, 357-363 |
| src/ramanchada2/spectrum/calibration/change\_x\_units.py                   |       21 |        3 |     86% |26, 42, 59 |
| src/ramanchada2/spectrum/calibration/normalize.py                          |       26 |        0 |    100% |           |
| src/ramanchada2/spectrum/calibration/scale\_xaxis.py                       |       18 |        3 |     83% |     31-33 |
| src/ramanchada2/spectrum/calibration/scale\_yaxis.py                       |        7 |        1 |     86% |        26 |
| src/ramanchada2/spectrum/calibration/set\_new\_xaxis.py                    |       10 |        3 |     70% |     27-29 |
| src/ramanchada2/spectrum/creators/\_\_init\_\_.py                          |        3 |        0 |    100% |           |
| src/ramanchada2/spectrum/creators/from\_cache\_or\_calc.py                 |       42 |        2 |     95% |    43, 62 |
| src/ramanchada2/spectrum/creators/from\_chada.py                           |        9 |        0 |    100% |           |
| src/ramanchada2/spectrum/creators/from\_delta\_lines.py                    |       28 |        1 |     96% |        45 |
| src/ramanchada2/spectrum/creators/from\_local\_file.py                     |       58 |        5 |     91% |54, 56, 72, 82, 94 |
| src/ramanchada2/spectrum/creators/from\_simulation.py                      |       25 |       14 |     44% |     45-61 |
| src/ramanchada2/spectrum/creators/from\_spectral\_component\_collection.py |       10 |        3 |     70% |     25-27 |
| src/ramanchada2/spectrum/creators/from\_stream.py                          |       75 |        6 |     92% |36-40, 47, 63 |
| src/ramanchada2/spectrum/creators/from\_test\_spe.py                       |       12 |        0 |    100% |           |
| src/ramanchada2/spectrum/creators/from\_theoretical\_lines.py              |       20 |        0 |    100% |           |
| src/ramanchada2/spectrum/creators/hdr\_from\_multi\_exposure.py            |       17 |        9 |     47% |     35-43 |
| src/ramanchada2/spectrum/filters/\_\_init\_\_.py                           |        3 |        0 |    100% |           |
| src/ramanchada2/spectrum/filters/add\_gaussian\_noise.py                   |       20 |        0 |    100% |           |
| src/ramanchada2/spectrum/filters/add\_gaussian\_noise\_drift.py            |       24 |        0 |    100% |           |
| src/ramanchada2/spectrum/filters/add\_poisson\_noise.py                    |       16 |        0 |    100% |           |
| src/ramanchada2/spectrum/filters/convolve.py                               |       21 |        2 |     90% |    47, 50 |
| src/ramanchada2/spectrum/filters/drop\_spikes.py                           |       32 |        6 |     81% |56-58, 105-107 |
| src/ramanchada2/spectrum/filters/dropna.py                                 |       17 |        0 |    100% |           |
| src/ramanchada2/spectrum/filters/moving\_average.py                        |       14 |        3 |     79% | 26-28, 47 |
| src/ramanchada2/spectrum/filters/moving\_median.py                         |       16 |        4 |     75% |12-16, 38, 60 |
| src/ramanchada2/spectrum/filters/pad\_zeros.py                             |       14 |        7 |     50% |     29-36 |
| src/ramanchada2/spectrum/filters/resampling.py                             |       65 |        6 |     91% |68, 78-79, 165, 172-173 |
| src/ramanchada2/spectrum/filters/sharpen\_lines.py                         |       49 |       33 |     33% |38-51, 73-88, 112-115 |
| src/ramanchada2/spectrum/filters/smoothing.py                              |       30 |       16 |     47% |     42-57 |
| src/ramanchada2/spectrum/filters/trim\_axes.py                             |       16 |        2 |     88% |     32-33 |
| src/ramanchada2/spectrum/multimap/\_\_init\_\_.py                          |        1 |        0 |    100% |           |
| src/ramanchada2/spectrum/multimap/spc.py                                   |       16 |        9 |     44% |     13-24 |
| src/ramanchada2/spectrum/peaks/\_\_init\_\_.py                             |        3 |        0 |    100% |           |
| src/ramanchada2/spectrum/peaks/find\_peaks.py                              |      118 |       35 |     70% |84-86, 110-135, 139-161 |
| src/ramanchada2/spectrum/peaks/find\_peaks\_BayesianGaussianMixture.py     |       14 |        6 |     57% |     42-50 |
| src/ramanchada2/spectrum/peaks/fit\_peaks.py                               |      118 |       19 |     84% |58-63, 66-70, 73-76, 86-89 |
| src/ramanchada2/spectrum/peaks/get\_fitted\_peaks.py                       |       18 |        9 |     50% |     45-56 |
| src/ramanchada2/spectrum/spectrum.py                                       |      193 |       36 |     81% |38, 71, 77, 80-83, 89, 98-100, 154, 201-207, 234, 237, 251, 254, 265-268, 280-287, 291-293 |
| src/ramanchada2/theoretical\_lines/\_\_init\_\_.py                         |        0 |        0 |    100% |           |
| src/ramanchada2/theoretical\_lines/model\_from\_lines.py                   |       56 |       56 |      0% |      1-84 |
| tests/conftest.py                                                          |       29 |        1 |     97% |        35 |
| tests/end\_to\_end/test\_from\_cache\_or\_calc.py                          |       33 |        0 |    100% |           |
| tests/end\_to\_end/test\_generate\_and\_fit.py                             |       33 |        0 |    100% |           |
| tests/hierarchy\_test.py                                                   |        7 |        0 |    100% |           |
| tests/io/experimental/test\_input.py                                       |       10 |        1 |     90% |        10 |
| tests/io/experimental/test\_txt\_columns.py                                |       29 |        0 |    100% |           |
| tests/io/simulated/crystal/test\_discrete\_lines\_dat.py                   |       12 |        0 |    100% |           |
| tests/io/simulated/crystal/test\_discrete\_lines\_out.py                   |        5 |        0 |    100% |           |
| tests/io/simulated/vasp/test\_vasp\_simulation\_dat.py                     |        7 |        0 |    100% |           |
| tests/misc/test\_argmin2d\_align.py                                        |       12 |        0 |    100% |           |
| tests/misc/test\_constants.py                                              |        7 |        0 |    100% |           |
| tests/peak/pearson4\_test.py                                               |       50 |        0 |    100% |           |
| tests/peak/test\_center\_amplitude.py                                      |      100 |        0 |    100% |           |
| tests/peak/test\_find\_peaks.py                                            |        5 |        0 |    100% |           |
| tests/peak/test\_fit\_peak\_multimodel\_small\_group.py                    |       96 |        0 |    100% |           |
| tests/protocols/test\_calibration\_figures.py                              |      183 |        0 |    100% |           |
| tests/protocols/test\_calibrationmodel.py                                  |      182 |       59 |     68% |126-129, 138-148, 173-207, 214-220, 233-234, 257-264, 269-270, 320-326, 348-349 |
| tests/protocols/test\_calmodel\_serialization.py                           |       93 |        0 |    100% |           |
| tests/protocols/test\_exclude\_lines.py                                    |       87 |        0 |    100% |           |
| tests/protocols/test\_laser\_zeroing\_position.py                          |       43 |        0 |    100% |           |
| tests/protocols/test\_match\_peaks4analysis\_limits.py                     |       81 |        0 |    100% |           |
| tests/protocols/test\_metadataextractor.py                                 |       16 |        1 |     94% |        19 |
| tests/protocols/test\_neon\_660.py                                         |       34 |        0 |    100% |           |
| tests/protocols/test\_nexus\_export.py                                     |      328 |        9 |     97% |105-110, 141, 445, 457 |
| tests/protocols/test\_qmatch\_robust\_filter.py                            |       47 |        0 |    100% |           |
| tests/protocols/test\_resolution.py                                        |       94 |        0 |    100% |           |
| tests/protocols/test\_twinning.py                                          |      384 |        0 |    100% |           |
| tests/protocols/test\_twinning\_cwa18134.py                                |      178 |        0 |    100% |           |
| tests/protocols/test\_xcal\_interpolator\_selection.py                     |       23 |        0 |    100% |           |
| tests/protocols/test\_ycalibration\_fit.py                                 |       97 |        0 |    100% |           |
| tests/protocols/test\_ycalibration\_range.py                               |       24 |        0 |    100% |           |
| tests/spectrum/creators/test\_from\_local\_file.py                         |       14 |        0 |    100% |           |
| tests/spectrum/creators/test\_from\_stream.py                              |       23 |        0 |    100% |           |
| tests/spectrum/creators/test\_spectrum\_init.py                            |       20 |        0 |    100% |           |
| tests/spectrum/filters/test\_convolve.py                                   |       21 |        0 |    100% |           |
| tests/spectrum/filters/test\_dropna.py                                     |       11 |        0 |    100% |           |
| tests/spectrum/filters/test\_resample\_NUDFT.py                            |       22 |        0 |    100% |           |
| tests/spectrum/filters/test\_resample\_spline.py                           |       16 |        0 |    100% |           |
| tests/spectrum/test\_calibration.py                                        |       11 |        0 |    100% |           |
| tests/spectrum/test\_central\_moments.py                                   |       31 |        0 |    100% |           |
| tests/spectrum/test\_filters.py                                            |       16 |        0 |    100% |           |
| tests/spectrum/test\_metadata.py                                           |       38 |        0 |    100% |           |
| tests/spectrum/test\_normalize.py                                          |       20 |        0 |    100% |           |
| tests/spectrum/test\_random\_generator\_seeds.py                           |       90 |        0 |    100% |           |
| tests/test\_matching\_stress.py                                            |       47 |        1 |     98% |        30 |
| tests/test\_plot\_style.py                                                 |      121 |        0 |    100% |           |
| tests/test\_plotting.py                                                    |       83 |        0 |    100% |           |
| **TOTAL**                                                                  | **9528** | **1710** | **82%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/h2020charisma/ramanchada2/COVERAGE-REPORT/badge.svg)](https://htmlpreview.github.io/?https://github.com/h2020charisma/ramanchada2/blob/COVERAGE-REPORT/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/h2020charisma/ramanchada2/COVERAGE-REPORT/endpoint.json)](https://htmlpreview.github.io/?https://github.com/h2020charisma/ramanchada2/blob/COVERAGE-REPORT/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fh2020charisma%2Framanchada2%2FCOVERAGE-REPORT%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/h2020charisma/ramanchada2/blob/COVERAGE-REPORT/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.