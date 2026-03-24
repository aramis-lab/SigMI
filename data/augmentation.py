from monai.transforms import (
    Spacingd,
    RandSpatialCropd,
    ResizeWithPadOrCropd,
    MapTransform,
    RandomizableTransform,
    LazyTransform,
)


class RandomMultiScalePatchd(RandomizableTransform, MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        patch_size,
        pixdim_choices,
        allow_missing_keys: bool = False,
        lazy: bool = True,
    ):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self)
        LazyTransform.__init__(self, lazy=lazy)

        self.patch_size = patch_size
        self.pixdim_choices = list(pixdim_choices)
        self._pixdim = None

    def randomize(self):
        idx = self.R.randint(len(self.pixdim_choices))
        self._pixdim = self.pixdim_choices[idx]

    def __call__(self, data, lazy=None):
        d = dict(data)
        self.randomize()

        lazy_ = self.lazy if lazy is None else lazy

        d = Spacingd(
            keys=self.keys,
            pixdim=self._pixdim,
            mode=("bilinear", "bilinear"),
            lazy=lazy_,
        )(d)

        d = RandSpatialCropd(
            keys=self.keys,
            roi_size=self.patch_size,
            random_size=False,
            lazy=lazy_,
        )(d)

        d = ResizeWithPadOrCropd(
            keys=self.keys,
            spatial_size=self.patch_size,
            lazy=lazy_,
        )(d)

        d["chosen_pixdim"] = self._pixdim
        return d
