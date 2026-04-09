from monai.transforms import (
    Spacingd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
)


class RandomSpacingd(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        pixdim_choices,
        allow_missing_keys: bool = False,
        lazy: bool = True,
    ):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.pixdim_choices = list(pixdim_choices)
        self.spacing_transform = None

    def randomize(self, lazy=None):
        idx = self.R.randint(len(self.pixdim_choices))
        self.spacing_transform = Spacingd(
            keys=self.keys,
            pixdim=self.pixdim_choices[idx],
            mode=("bilinear",) * len(self.keys),
            lazy=self.lazy if lazy is None else lazy,
        )

    def __call__(self, data, lazy=None):
        d = dict(data)
        self.randomize(lazy=lazy)

        d = self.spacing_transform(d)

        return d
