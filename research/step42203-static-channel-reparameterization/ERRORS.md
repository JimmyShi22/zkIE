# Preserved engineering failures

Initial10796dc calibration stopped before layer0: old .20.2 fixture rows omit
`length`; calibration raised KeyError('length'). All five initial logs are kept
under internal evidence/initial-failed/. No parameters or model results from
that attempt were accepted. Fixture preparation now derives length from the
unchanged token-ID list. Calibration/test membership and token sequences remain
unchanged; corrected fixture/source hashes are recorded before calibration.
