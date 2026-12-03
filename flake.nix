{
  description = "Sputnik Genesis — reproducible CPU research environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forEachSystem = fn: nixpkgs.lib.genAttrs systems
        (system: fn (import nixpkgs { inherit system; }));
    in
    {
      devShells = forEachSystem (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            # G001 is plain Python 3 with no third-party dependencies.
            python3
            git
          ];

          # Do not let an unrelated user's Python site-packages affect the runs.
          shellHook = ''
            export PYTHONNOUSERSITE=1
          '';
        };
      });
    };
}
