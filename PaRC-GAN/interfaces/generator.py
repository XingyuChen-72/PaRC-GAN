"""Shape contract only. The generator implementation is withheld during review."""


class PaRCGenerator:
    """Inputs: z [B,Z], crops [B], labels [B], attributes [B,9],
    leaf/support [B,1,H,W]. Intended output: RGB [B,3,H,W].
    This is an interface placeholder with no parameters, modules or computation.
    """

    def forward(self, z, crops, labels, attributes, leaf, support):
        raise NotImplementedError("Generator implementation is not part of the review release.")
